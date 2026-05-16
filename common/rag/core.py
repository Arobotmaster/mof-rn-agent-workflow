from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import CSVLoader, PyMuPDFLoader, TextLoader
from langchain_community.vectorstores import Chroma
from langchain_siliconflow import ChatSiliconFlow, SiliconFlowEmbeddings
from pydantic import BaseModel, Field

from .ocr import OCRPageResult, DeepseekLocalOCR

logger = logging.getLogger(__name__)

try:
    from langchain_community.document_loaders import Docx2txtLoader

    HAS_DOCX = True
except Exception:  # pragma: no cover - optional dependency
    Docx2txtLoader = None  # type: ignore
    HAS_DOCX = False

SUPPORTED_EXTS = {
    ".pdf",
    ".txt",
    ".md",
    ".mmd",
    ".markdown",
    ".log",
    ".py",
    ".json",
    ".yaml",
    ".yml",
    ".html",
    ".htm",
    ".csv",
    ".docx",
}


class GradeDocuments(BaseModel):
    binary_score: str = Field(description="'yes' or 'no'")


class GroundingCheck(BaseModel):
    grounded: bool = Field(description="True if answer is supported by provided docs")
    reason: str = Field(description="Short justification")


class RAGService:
    """Encapsulate document ingestion, indexing, and querying for RAG workflows."""

    def __init__(
        self,
        *,
        vector_db_dir: str,
        embedding_model: str = "Qwen/Qwen3-Embedding-8B",
        llm_model: str = "moonshotai/Kimi-K2-Instruct-0905",
        grader_model: str = "Qwen/Qwen3-Next-80B-A3B-Instruct",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        default_top_k: int = 8,
        pdf_ocr_mode: str = "auto",
        pdf_ocr_prompt: str = "<|grounding|>Convert the document to markdown.",
        pdf_ocr_dpi: int = 96,
        pdf_ocr_output_dir: Optional[str] = None,
        deepseek_home: Optional[str] = None,
        deepseek_model_path: Optional[str] = None,
        deepseek_cuda_devices: Optional[str] = None,
        require_deepseek_ocr: bool = False,
    ) -> None:
        self.vector_db_dir = Path(vector_db_dir)
        self.vector_db_dir.mkdir(parents=True, exist_ok=True)

        self.api_key = api_key or os.getenv("SILICONFLOW_API_KEY")
        self.base_url = base_url or os.getenv(
            "SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1"
        )
        self.default_top_k = default_top_k
        self.pdf_ocr_mode = (pdf_ocr_mode or "auto").lower()
        self.pdf_ocr_prompt = pdf_ocr_prompt
        self.pdf_ocr_dpi = pdf_ocr_dpi
        if self.pdf_ocr_mode not in {
            "auto",
            "always",
            "never",
            "disabled",
            "fallback",
            "force",
            "empty_pages",
        }:
            logger.warning("Unknown pdf_ocr_mode '%s', falling back to 'auto'", pdf_ocr_mode)
            self.pdf_ocr_mode = "auto"

        self.require_deepseek_ocr = require_deepseek_ocr

        self.deepseek_home = Path(deepseek_home).expanduser() if deepseek_home else None
        self.deepseek_model_path = (
            Path(deepseek_model_path).expanduser()
            if deepseek_model_path
            else None
        )
        self.deepseek_cuda_devices = deepseek_cuda_devices

        if self.deepseek_home is None and self.pdf_ocr_mode not in {"disabled", "never"}:
            if self.require_deepseek_ocr:
                raise ValueError(
                    "DeepSeek OCR requires rag_deepseek_home (path to DeepSeek-OCR project) to be configured"
                )
            logger.warning(
                "DeepSeek OCR disabled because rag_deepseek_home is not configured. "
                "Falling back to PyMuPDF text extraction."
            )
            self.pdf_ocr_mode = "disabled"
            self.deepseek_model_path = None
            self.deepseek_cuda_devices = None

        self.embeddings = SiliconFlowEmbeddings(
            model=embedding_model,
            siliconflow_api_key=self.api_key,
            base_url=self.base_url,
        )

        self.llm = ChatSiliconFlow(
            model=llm_model,
            api_key=self.api_key,
            base_url=self.base_url,
            temperature=0.1,
        )

        self.grader_llm = ChatSiliconFlow(
            model=grader_model,
            api_key=self.api_key,
            base_url=self.base_url,
            temperature=0,
        )

        self._deepseek_runner: Optional[DeepseekLocalOCR]
        self.pdf_ocr_output_path: Optional[Path] = None
        if pdf_ocr_output_dir:
            try:
                output_path = Path(pdf_ocr_output_dir).expanduser()
                output_path.mkdir(parents=True, exist_ok=True)
                self.pdf_ocr_output_path = output_path
            except Exception as exc:  # pragma: no cover - fs permissions
                logger.warning(
                    "Failed to prepare OCR output directory %s: %s",
                    pdf_ocr_output_dir,
                    exc,
                )
        if self.pdf_ocr_output_path is None:
            default_output = self.vector_db_dir / "_ocr_exports"
            default_output.mkdir(parents=True, exist_ok=True)
            self.pdf_ocr_output_path = default_output

        self._deepseek_runner = None
        if self.pdf_ocr_mode not in {"disabled", "never"} and self.deepseek_home is not None:
            try:
                self._deepseek_runner = DeepseekLocalOCR(
                    project_dir=self.deepseek_home,
                    model_path=self.deepseek_model_path,
                    default_prompt=pdf_ocr_prompt,
                    cuda_devices=self.deepseek_cuda_devices,
                )
            except Exception as exc:  # pragma: no cover - initialization failure
                if self.require_deepseek_ocr:
                    raise RuntimeError(f"Failed to initialize DeepSeek OCR runner: {exc}") from exc
                logger.warning("DeepSeek OCR initialization failed: %s. Falling back to default PDF loader.", exc)
                self._deepseek_runner = None
                self.pdf_ocr_mode = "disabled"

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )

        self.rag_chain = (
            ChatPromptTemplate.from_template(
                "基于以下文档回答问题，如果不确定请说不知道。\n\n文档: {context}\n问题: {question}\n回答:"
            )
            | self.llm
            | StrOutputParser()
        )
        self.grader_chain = (
            ChatPromptTemplate.from_template(
                "评估文档是否与问题相关。\n文档: {document}\n问题: {question}\n回答 'yes' 表示相关，'no' 表示不相关。"
            )
            | self.grader_llm.with_structured_output(GradeDocuments)
        )
        self.hallucination_chain = (
            ChatPromptTemplate.from_template(
                "# 角色与任务\n"
                "你是通用事实核对专家。你的任务是判断候选答案是否得到文档的充分支持。\n\n"
                "# 核心原则\n"
                "- **严格基于文档**：关键结论必须在文档中有明确依据\n"
                "- **识别冲突**：如果答案与文档冲突，判定为不支持\n"
                "- **避免过度推理**：如果文档未明确提及，判定为不支持\n\n"
                "# 输入内容\n"
                "**候选答案**:\n{answer}\n\n"
                "**支持文档**（多个文档用空行分隔）:\n{context}\n\n"
                "# 输出格式\n"
                "返回结构化输出：\n"
                "- **grounded**: 布尔值，答案是否得到文档充分支持\n"
                "- **reason**: 简短理由（说明支持/不支持的依据）\n\n"
                "# 重要提醒\n"
                "只有当文档**明确支持**答案的关键结论时，才判定为 grounded=true。"
            )
            | self.grader_llm.with_structured_output(GroundingCheck)
        )

    def _hash_inputs(self, inputs: Sequence[str]) -> str:
        digest = hashlib.md5()
        for item in sorted(inputs):
            digest.update(item.encode("utf-8"))
        return digest.hexdigest()

    def _iter_files(self, inputs: Sequence[str]) -> Iterable[Path]:
        for raw in inputs:
            path = Path(raw).expanduser()
            if not path.exists():
                logger.warning("Skipping missing path: %s", raw)
                continue
            if path.is_dir():
                for sub in sorted(path.rglob("*")):
                    if sub.is_file() and sub.suffix.lower() in SUPPORTED_EXTS:
                        yield sub
                continue
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTS:
                yield path
            else:
                logger.warning("Unsupported file type skipped: %s", raw)

    def _load_and_split(self, inputs: Sequence[str]) -> Tuple[List[Document], int]:
        raw_documents: List[Document] = []
        for file_path in self._iter_files(inputs):
            suffix = file_path.suffix.lower()
            try:
                if suffix == ".pdf":
                    docs = self._load_pdf_documents(file_path)
                elif suffix in {
                    ".txt",
                    ".md",
                    ".mmd",
                    ".markdown",
                    ".log",
                    ".py",
                    ".json",
                    ".yaml",
                    ".yml",
                    ".html",
                    ".htm",
                }:
                    docs = TextLoader(str(file_path), encoding="utf-8").load()
                elif suffix == ".csv":
                    docs = CSVLoader(str(file_path)).load()
                elif suffix == ".docx":
                    if HAS_DOCX and Docx2txtLoader is not None:
                        docs = Docx2txtLoader(str(file_path)).load()
                    else:
                        logger.warning(
                            ".docx requires docx2txt dependency. Skipped: %s", file_path
                        )
                        continue
                else:
                    logger.warning("Unsupported file type skipped: %s", file_path)
                    continue
            except Exception as exc:  # pragma: no cover - loader behaviour
                logger.exception("Failed to load %s: %s", file_path, exc)
                continue

            for doc in docs:
                doc.metadata.update(
                    {"source_file": file_path.name, "source_path": str(file_path)}
                )
            raw_documents.extend(docs)

        splits = self.text_splitter.split_documents(raw_documents)
        return splits, len(raw_documents)

    def _load_pdf_documents(self, file_path: Path) -> List[Document]:
        """Load PDF documents, optionally running OCR for scanned pages."""
        fallback_docs = PyMuPDFLoader(str(file_path)).load()
        if self._deepseek_runner is None:
            return fallback_docs

        mode = self.pdf_ocr_mode
        if mode in {"never", "disabled"}:
            return fallback_docs

        # Determine if we should run OCR based on mode
        should_use_ocr = mode in {"always", "force"}
        if not should_use_ocr:
            combined_length = sum(len(doc.page_content.strip()) for doc in fallback_docs)
            if mode in {"auto", "fallback"}:
                should_use_ocr = combined_length < 20
            elif mode == "empty_pages":
                should_use_ocr = any(not doc.page_content.strip() for doc in fallback_docs)

        if not should_use_ocr:
            return fallback_docs

        target_output_dir = self.pdf_ocr_output_path / file_path.stem
        try:
            ocr_pages = self._deepseek_runner.ocr_pdf(  # type: ignore[union-attr]
                file_path,
                output_dir=target_output_dir,
                dpi=self.pdf_ocr_dpi,
                prompt=self.pdf_ocr_prompt,
            )
        except Exception as exc:  # pragma: no cover - local runner failure
            logger.error("DeepSeek OCR failed for %s: %s", file_path, exc)
            return fallback_docs

        fallback_map: Dict[int, Document] = {}
        for idx, doc in enumerate(fallback_docs):
            page_idx = doc.metadata.get("page")
            if isinstance(page_idx, int):
                fallback_map[page_idx + 1] = doc
            else:
                fallback_map[idx + 1] = doc

        documents: List[Document] = []
        processed_pages: List[OCRPageResult] = []
        for page in ocr_pages:
            text = page.content
            used_fallback = False
            fallback_doc = fallback_map.get(page.page_number)

            if page.is_noisy and fallback_doc is not None:
                text = fallback_doc.page_content
                used_fallback = True
            elif not text.strip() and fallback_doc is not None:
                text = fallback_doc.page_content
                used_fallback = True

            source = "pymupdf" if used_fallback else page.source
            metadata: Dict[str, object] = {
                "page": page.page_number,
                "source_file": file_path.name,
                "source_path": str(file_path),
                "ocr_source": source,
            }
            if page.image_path:
                metadata["ocr_image_path"] = page.image_path

            if page.image_path:
                metadata["ocr_image_path"] = page.image_path

            if not used_fallback:
                runner_model = None
                if (
                    self._deepseek_runner is not None
                    and getattr(self._deepseek_runner, "model_path", None) is not None
                ):
                    runner_model = str(self._deepseek_runner.model_path)
                if runner_model:
                    metadata["ocr_model"] = runner_model
                metadata["ocr_raw_chars"] = len(page.raw_content or "")
                if page.is_noisy:
                    metadata["ocr_flag"] = "noisy"

            documents.append(Document(page_content=text, metadata=metadata))
            processed_pages.append(
                OCRPageResult(
                    page_number=page.page_number,
                    content=text,
                    raw_content=page.raw_content if not used_fallback else None,
                    is_noisy=page.is_noisy,
                    source=source,
                    image_path=page.image_path,
                )
            )

        if not documents:
            return fallback_docs

        self._save_ocr_output(file_path, processed_pages)

        return documents

    def _save_ocr_output(self, file_path: Path, pages: List[OCRPageResult]) -> None:
        if not self.pdf_ocr_output_path or not pages:
            return
        aggregate_file = self.pdf_ocr_output_path / (file_path.stem + ".md")
        per_page_dir = self.pdf_ocr_output_path / file_path.stem
        try:
            per_page_dir.mkdir(parents=True, exist_ok=True)
            images_dir = per_page_dir / "images"
            images_dir.mkdir(parents=True, exist_ok=True)
            with aggregate_file.open("w", encoding="utf-8") as handle:
                handle.write(f"# OCR Export: {file_path.name}\n\n")
                for page in pages:
                    handle.write(f"## Page {page.page_number}\n\n")
                    handle.write(page.content)
                    handle.write("\n\n")
                    page_file = per_page_dir / f"page-{page.page_number:03d}.md"
                    with page_file.open("w", encoding="utf-8") as page_handle:
                        page_handle.write(page.content)
                    if page.image_path:
                        src_path = Path(page.image_path)
                        target_path = images_dir / f"page-{page.page_number:03d}{src_path.suffix or '.png'}"
                        try:
                            if src_path.exists() and src_path.resolve() != target_path.resolve():
                                shutil.copy2(src_path, target_path)
                        except Exception as copy_exc:  # pragma: no cover - best effort
                            logger.debug("Failed to copy OCR image %s -> %s: %s", src_path, target_path, copy_exc)

            source_images_dir = self.pdf_ocr_output_path / file_path.stem / "images"
            if source_images_dir.exists() and source_images_dir.resolve() != images_dir.resolve():
                for src in source_images_dir.glob("*"):
                    if src.is_file():
                        dst = images_dir / src.name
                        try:
                            if src.resolve() != dst.resolve():
                                shutil.copy2(src, dst)
                        except Exception as copy_exc:  # pragma: no cover - best effort
                            logger.debug("Failed to copy DeepSeek image %s -> %s: %s", src, dst, copy_exc)

            layouts_pdf = self.pdf_ocr_output_path / file_path.stem / (
                file_path.name.replace(".pdf", "_layouts.pdf")
            )
            if layouts_pdf.exists():
                target_layout = per_page_dir / layouts_pdf.name
                try:
                    if layouts_pdf.resolve() != target_layout.resolve():
                        shutil.copy2(layouts_pdf, target_layout)
                except Exception as copy_exc:  # pragma: no cover - best effort
                    logger.debug(
                        "Failed to copy DeepSeek layout PDF %s -> %s: %s", layouts_pdf, target_layout, copy_exc
                    )
        except Exception as exc:  # pragma: no cover - fs errors
            logger.error("Failed to write OCR output for %s: %s", file_path, exc)

    def _open_collection(self, name: str) -> Chroma:
        """Open an existing persisted Chroma collection."""
        raw_path = Path(name).expanduser()
        candidates = []
        default_path = self.vector_db_dir / name
        candidates.append(default_path)
        if raw_path != default_path:
            candidates.append(raw_path)

        # Common fallback: user might store collections under ~/langgraph/vector_db
        home_default = Path.home() / "langgraph" / "vector_db" / name
        if home_default not in candidates:
            candidates.append(home_default)

        # Deduplicate while preserving order
        seen = set()
        unique_candidates = []
        for candidate in candidates:
            if candidate not in seen:
                unique_candidates.append(candidate)
                seen.add(candidate)

        target_path = next((p for p in unique_candidates if p.exists()), None)
        if target_path is None:
            checked = ", ".join(str(p) for p in unique_candidates)
            raise FileNotFoundError(f"Collection not found: {name}; checked: {checked}")

        return Chroma(
            persist_directory=str(target_path),
            embedding_function=self.embeddings,
            collection_name=name,
        )

    def _create_or_update_collection(
        self, name: str, documents: List[Document]
    ) -> Chroma:
        path = self.vector_db_dir / name
        if path.exists() and list(path.glob("*.sqlite3")):
            vectorstore = Chroma(
                persist_directory=str(path),
                embedding_function=self.embeddings,
                collection_name=name,
            )
            if documents:
                vectorstore.add_documents(documents)
                vectorstore.persist()
            return vectorstore

        vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=str(path),
            collection_name=name,
        )
        vectorstore.persist()
        return vectorstore

    async def index(
        self, inputs: Sequence[str], *, collection_name: Optional[str] = None
    ) -> Dict[str, object]:
        if not inputs:
            raise ValueError("No input paths provided.")

        documents, raw_count = await asyncio.to_thread(self._load_and_split, inputs)
        if not documents:
            raise ValueError("No supported documents found.")

        name = collection_name or f"collection_{self._hash_inputs(inputs)}"
        vectorstore = await asyncio.to_thread(
            self._create_or_update_collection, name, documents
        )

        def _count() -> int:
            try:
                return vectorstore._collection.count()
            except Exception:  # pragma: no cover - backend specific
                return len(documents)

        chunk_count = await asyncio.to_thread(_count)

        return {
            "collection_name": name,
            "chunks": chunk_count,
            "documents": raw_count,
        }

    async def query(
        self,
        collection_name: str,
        question: str,
        *,
        k: Optional[int] = None,
        use_grading: bool = False,
    ) -> Dict[str, object]:
        if not question:
            raise ValueError("Question is required.")

        vectorstore = await asyncio.to_thread(self._open_collection, collection_name)
        retriever = vectorstore.as_retriever(search_kwargs={"k": k or self.default_top_k})
        documents = await retriever.ainvoke(question)

        if use_grading and documents:
            filtered: List[Document] = []
            for doc in documents:
                try:
                    result = await self.grader_chain.ainvoke(
                        {"document": doc.page_content, "question": question}
                    )
                    if result.binary_score.lower() == "yes":
                        filtered.append(doc)
                except Exception:  # pragma: no cover - grading failures
                    filtered.append(doc)
            documents = filtered

        if not documents:
            return {
                "answer": "No relevant documents found.",
                "num_sources": 0,
                "source_files": [],
            }

        context = "\n\n".join(doc.page_content for doc in documents)
        answer = await self.rag_chain.ainvoke({"context": context, "question": question})
        source_files = [
            doc.metadata.get("source_file", "Unknown")
            for doc in documents
            if doc.metadata is not None
        ]

        return {
            "answer": answer,
            "num_sources": len(documents),
            "source_files": sorted(set(source_files)),
        }

    async def retrieve_docs(
        self,
        collection_name: str,
        question: str,
        *,
        k: Optional[int] = None,
        use_grading: bool = False,
    ) -> List[Document]:
        """Retrieve top-k docs (optionally graded) without generating an answer."""
        vectorstore = await asyncio.to_thread(self._open_collection, collection_name)
        retriever = vectorstore.as_retriever(search_kwargs={"k": k or self.default_top_k})
        documents = await retriever.ainvoke(question)
        if use_grading and documents:
            filtered: List[Document] = []
            for doc in documents:
                try:
                    result = await self.grader_chain.ainvoke(
                        {"document": doc.page_content, "question": question}
                    )
                    if result.binary_score.lower() == "yes":
                        filtered.append(doc)
                except Exception:
                    filtered.append(doc)
            documents = filtered
        return documents

    async def grade_document(self, question: str, doc: Document) -> bool:
        """Return True if a single document is relevant to the question."""
        try:
            result = await self.grader_chain.ainvoke(
                {"document": doc.page_content, "question": question}
            )
            return result.binary_score.lower() == "yes"
        except Exception:  # pragma: no cover - grading failures default to True
            return True

    async def generate_from_docs(self, question: str, docs: List[Document]) -> str:
        """Generate an answer from provided docs using the rag_chain template."""
        context = "\n\n".join([d.page_content for d in docs])
        return await self.rag_chain.ainvoke({"context": context, "question": question})

    async def check_hallucination(self, answer: str, docs: List[Document]) -> Tuple[bool, str]:
        """Return (is_grounded, reason)."""
        context = "\n\n".join([d.page_content for d in docs])
        try:
            result = await self.hallucination_chain.ainvoke({"answer": answer, "context": context})
            return bool(result.grounded), result.reason
        except Exception as exc:
            # Fail open: assume grounded but record reason
            return True, f"check failed: {exc}"

    async def rewrite_query(self, question: str) -> str:
        """Rewrite the question to improve retrieval, returning a concise query string."""
        prompt = ChatPromptTemplate.from_template(
            "# 角色与任务\n"
            "你是通用查询优化专家。你的任务是将用户问题改写为更适合文献检索/向量检索的查询语句。\n\n"
            "# 核心原则\n"
            "- **提取核心概念**：识别问题中的关键实体和属性\n"
            "- **简洁明确**：去除冗余词汇，保留检索关键词\n"
            "- **语义等价**：改写后的查询应与原问题语义一致\n\n"
            "# 输入问题\n"
            "{q}\n\n"
            "# 输出格式\n"
            "只输出优化后的查询语句，不要解释或添加其他内容。\n\n"
            "# 示例\n"
            "问题: 我想了解一下关于MOF材料在CO2捕获方面的最新研究进展有哪些？\n"
            "查询: MOF材料 CO2捕获 最新研究进展"
        )
        chain = prompt | self.llm | StrOutputParser()
        rewritten = await chain.ainvoke({"q": question})
        return rewritten.strip()

    def list_collections(self) -> List[Dict[str, object]]:
        collections: List[Dict[str, object]] = []
        if not self.vector_db_dir.exists():
            return collections

        for path in sorted(self.vector_db_dir.iterdir()):
            if not path.is_dir():
                continue
            if not list(path.glob("*.sqlite3")):
                continue

            entry: Dict[str, object] = {
                "name": path.name,
                "path": str(path),
                "created_at": datetime.fromtimestamp(
                    path.stat().st_mtime, tz=UTC
                ).isoformat(),
            }
            try:
                chroma = Chroma(
                    persist_directory=str(path),
                    embedding_function=None,
                    collection_name=path.name,
                )
                entry["count"] = chroma._collection.count()
            except Exception:  # pragma: no cover - backend specific
                entry["count"] = None
            collections.append(entry)
        return collections
