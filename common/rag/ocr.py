"""OCR helpers for converting PDFs to markdown/text using local DeepSeek-OCR."""

from __future__ import annotations

import importlib
import logging
import os
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import html
import re

logger = logging.getLogger(__name__)


_BREAK_TAG_RE = re.compile(r"</?(?:p|div|br|li|tr|table|h[1-6])[^>]*>", re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")
_REPEATED_WORD_RE = re.compile(r"\b(\w{1,12})\b(?:\s+\1){4,}", re.IGNORECASE)
_REPEATED_CHAR_RE = re.compile(r"(.)\1{8,}")


@dataclass(frozen=True)
class OCRPageResult:
    """Container for OCR output for a single PDF page."""

    page_number: int
    content: str
    raw_content: Optional[str] = None
    is_noisy: bool = False
    source: str = "deepseek"
    image_path: Optional[str] = None


class DeepseekLocalOCR:
    """Invoke the official DeepSeek-OCR PDF pipeline and parse Markdown output."""

    def __init__(
        self,
        *,
        project_dir: Path,
        model_path: Optional[Path] = None,
        default_prompt: str = "<image>\nFree OCR.",
        cuda_devices: Optional[str] = None,
    ) -> None:
        self.project_dir = project_dir
        if not self.project_dir.exists():
            raise FileNotFoundError(f"DeepSeek-OCR project directory not found: {project_dir}")

        self.config_path = self.project_dir / "config.py"
        self.script_path = self.project_dir / "run_dpsk_ocr_pdf.py"
        if not self.config_path.exists() or not self.script_path.exists():
            raise FileNotFoundError(
                "DeepSeek-OCR project missing config.py or run_dpsk_ocr_pdf.py"
            )

        project_str = str(self.project_dir)
        if project_str not in sys.path:
            sys.path.insert(0, project_str)

        self.model_path = Path(model_path) if model_path else None
        self.default_prompt = default_prompt
        self.cuda_devices = cuda_devices

        if cuda_devices:
            os.environ.setdefault("CUDA_VISIBLE_DEVICES", cuda_devices)

        try:
            import torch  # type: ignore

            if getattr(torch.version, "cuda", None) == "11.8":
                os.environ.setdefault("TRITON_PTXAS_PATH", "/usr/local/cuda-11.8/bin/ptxas")
        except Exception:  # pragma: no cover
            pass

    def _load_config_module(self) -> Tuple[object, str]:
        module_name = f"deepseek_config_{uuid.uuid4().hex}"
        spec = importlib.util.spec_from_file_location(module_name, self.config_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        sys.modules["config"] = module
        spec.loader.exec_module(module)  # type: ignore[union-attr]
        return module, module_name

    def ocr_pdf(
        self,
        pdf_path: Path,
        *,
        output_dir: Path,
        dpi: int,
        prompt: Optional[str] = None,
    ) -> List[OCRPageResult]:
        """Run DeepSeek-OCR in a subprocess using the deepseek-ocr conda environment."""
        import subprocess
        import shutil
        
        prompt_text = prompt or self.default_prompt
        output_dir.mkdir(parents=True, exist_ok=True)
        pdf_name = pdf_path.name
        
        # 备份原config.py
        config_backup = self.config_path.with_suffix(".py.backup")
        shutil.copy2(self.config_path, config_backup)
        
        try:
            # 读取原配置
            with self.config_path.open("r") as f:
                original_config = f.read()
            
            # 生成新配置
            new_config_lines = []
            for line in original_config.split("\n"):
                if line.strip().startswith("MODEL_PATH"):
                    if self.model_path:
                        new_config_lines.append(f'MODEL_PATH = "{self.model_path}"')
                    else:
                        new_config_lines.append(line)
                elif line.strip().startswith("INPUT_PATH"):
                    new_config_lines.append(f'INPUT_PATH = "{pdf_path}"')
                elif line.strip().startswith("OUTPUT_PATH"):
                    new_config_lines.append(f'OUTPUT_PATH = "{output_dir}"')
                elif line.strip().startswith("PROMPT"):
                    new_config_lines.append(f'PROMPT = "{prompt_text}"')
                else:
                    new_config_lines.append(line)
            
            # 写入新配置
            with self.config_path.open("w") as f:
                f.write("\n".join(new_config_lines))
            
            # 🔴 优先使用指定的python路径,否则使用conda run
            deepseek_python = os.getenv("RAG_DEEPSEEK_PYTHON")
            
            if deepseek_python and Path(deepseek_python).exists():
                # 方案1: 使用指定的conda环境python路径（推荐）
                cmd = [deepseek_python, str(self.script_path)]
                logger.info(f"Using DeepSeek-OCR python: {deepseek_python}")
            else:
                # 方案2: 使用conda run（fallback）
                cmd = [
                    "conda", "run",
                    "-n", "deepseek-ocr",
                    "--no-capture-output",
                    "python",
                    str(self.script_path)
                ]
                logger.info(f"Using conda run for DeepSeek-OCR")
            
            logger.info(f"Running DeepSeek-OCR for: {pdf_path}")
            
            # 设置环境变量和工作目录
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = self.cuda_devices or "0"
            env["VLLM_USE_V1"] = "0"
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=600,  # 10分钟超时
                env=env,
                cwd=str(self.project_dir),  # 设置工作目录
            )
            
            if result.returncode != 0:
                logger.error(f"DeepSeek-OCR failed: {result.stderr}")
                raise RuntimeError(f"DeepSeek-OCR subprocess failed: {result.stderr}")
            
            logger.info(f"DeepSeek-OCR completed successfully")
            
        finally:
            # 恢复原配置
            if config_backup.exists():
                shutil.move(config_backup, self.config_path)
        
        # 读取OCR输出
        mmd_path = output_dir / pdf_name.replace("pdf", "mmd")
        if not mmd_path.exists():
            raise FileNotFoundError(f"DeepSeek OCR did not produce {mmd_path}")

        with mmd_path.open("r", encoding="utf-8") as handle:
            content = handle.read()

        segments = [seg.strip() for seg in content.split("<--- Page Split --->")]
        if segments and not segments[-1]:
            segments = segments[:-1]

        images_dir = output_dir / "images"
        image_dir_str = str(images_dir) if images_dir.exists() else None

        results: List[OCRPageResult] = []
        for index, text in enumerate(segments, start=1):
            cleaned_text, is_noisy = _clean_ocr_content(text)
            final_text = cleaned_text if cleaned_text else text
            results.append(
                OCRPageResult(
                    page_number=index,
                    content=final_text,
                    raw_content=text,
                    is_noisy=is_noisy,
                    source="deepseek",
                    image_path=image_dir_str,
                )
            )

        return results


def _clean_ocr_content(text: str) -> tuple[str, bool]:
    if not text:
        return "", True

    original_len = len(text)
    cleaned = html.unescape(text)
    cleaned = cleaned.replace("<br>", "\n").replace("<br/>", "\n").replace("<br />", "\n")
    cleaned = _BREAK_TAG_RE.sub("\n", cleaned)
    cleaned = _TAG_RE.sub(" ", cleaned)
    cleaned = _REPEATED_WORD_RE.sub(lambda m: f"{m.group(1)} {m.group(1)} {m.group(1)}", cleaned)
    cleaned = _REPEATED_CHAR_RE.sub(lambda m: m.group(1) * 3, cleaned)
    cleaned = cleaned.replace("\r", "\n")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r" *\n *", "\n", cleaned)
    cleaned = cleaned.strip()

    alpha_count = sum(1 for ch in cleaned if ch.isalpha())
    words = re.findall(r"\b\w+\b", cleaned.lower())
    unique_ratio = (len(set(words)) / len(words)) if words else 1.0
    unique_chars = len(set(cleaned.lower()))
    char_repetitive = unique_chars <= 3 and len(cleaned) > 200
    is_repetitive = unique_ratio < 0.12 and len(words) > 80
    is_noisy = (alpha_count < 40 and original_len > 600) or is_repetitive or char_repetitive
    return cleaned, is_noisy


    def ocr_pdf(
        self,
        pdf_path: Path,
        *,
        dpi: int = 96,
        page_numbers: Optional[Sequence[int]] = None,
        image_output_dir: Optional[Path] = None,
    ) -> List[OCRPageResult]:
        """Convert a PDF to markdown/text using OCR."""
        scale = dpi / 72.0
        matrix = fitz.Matrix(scale, scale)

        results: List[OCRPageResult] = []
        image_dir: Optional[Path] = None
        if image_output_dir is not None:
            image_dir = Path(image_output_dir)
            image_dir.mkdir(parents=True, exist_ok=True)

        document = fitz.open(pdf_path)
        try:
            selected_pages: Optional[set[int]] = (
                set(int(n) for n in page_numbers) if page_numbers else None
            )
            for index, page in enumerate(document, start=1):
                if selected_pages is not None and index not in selected_pages:
                    continue
                pixmap = page.get_pixmap(matrix=matrix, alpha=False)
                png_bytes = pixmap.tobytes("png")
                image_path: Optional[str] = None
                if image_dir is not None:
                    file_name = f"page-{index:03d}.png"
                    target_path = image_dir / file_name
                    pixmap.save(str(target_path))
                    image_path = str(target_path)
                try:
                    raw_content = self._run_request(png_bytes).strip()
                except Exception as exc:  # pragma: no cover - network failure
                    logger.error("OCR failed for %s page %s: %s", pdf_path, index, exc)
                    continue
                cleaned, is_noisy = _clean_ocr_content(raw_content)
                content = cleaned if cleaned else raw_content
                if content:
                    results.append(
                        OCRPageResult(
                            page_number=index,
                            content=content,
                            raw_content=raw_content,
                            is_noisy=is_noisy,
                            image_path=image_path,
                        )
                    )
        finally:
            document.close()
        return results

    def ocr_page(
        self,
        pdf_path: Path,
        page_number: int,
        *,
        dpi: int = 96,
    ) -> OCRPageResult | None:
        """OCR a single page and return the result."""
        pages = self.ocr_pdf(pdf_path, dpi=dpi, page_numbers=[page_number])
        return pages[0] if pages else None

    def ocr_pages_to_documents(
        self, page_results: Sequence[OCRPageResult], *, source_path: Path
    ) -> List[dict]:
        """Return serializable document payloads for OCR page results."""
        documents: List[dict] = []
        for result in page_results:
            metadata = {
                "page": result.page_number,
                "ocr_source": result.source,
                "ocr_raw_chars": len(result.raw_content or ""),
                "source_path": str(source_path),
                "source_file": source_path.name,
            }
            if result.source == "siliconflow":
                metadata["ocr_model"] = self.model
            if result.is_noisy:
                metadata["ocr_flag"] = "noisy"

            if result.image_path:
                metadata["ocr_image_path"] = result.image_path

            documents.append({"page_content": result.content, "metadata": metadata})
        return documents
