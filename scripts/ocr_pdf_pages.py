#!/usr/bin/env python
"""Run DeepSeek-OCR locally and export per-page Markdown files."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Iterable, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common.rag.ocr import DeepseekLocalOCR


def _parse_pages(raw: str) -> List[int]:
    pages: List[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            start = int(start_s)
            end = int(end_s)
            if start > end:
                start, end = end, start
            pages.extend(range(start, end + 1))
        else:
            pages.append(int(part))
    seen = set()
    unique: List[int] = []
    for page in pages:
        if page not in seen:
            unique.append(page)
            seen.add(page)
    return unique


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OCR a PDF using DeepSeek-OCR (local vLLM).")
    parser.add_argument("pdf", type=Path, help="Path to the PDF to OCR")
    parser.add_argument("--pages", type=str, default="", help="Comma separated list or ranges (e.g. 1,3-5)")
    parser.add_argument("--dpi", type=int, default=96, help="Rendering DPI (default: 96)")
    parser.add_argument(
        "--prompt",
        type=str,
        default="<image>\nFree OCR.",
        help="Prompt sent to the OCR model (defaults to DeepSeek config value).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("paper"),
        help="Directory to store outputs (default: ./paper).",
    )
    parser.add_argument(
        "--deepseek-home",
        type=Path,
        default=os.environ.get("RAG_DEEPSEEK_HOME"),
        help="Path to DeepSeek-OCR-vllm project (defaults to RAG_DEEPSEEK_HOME).",
    )
    parser.add_argument(
        "--deepseek-model",
        type=Path,
        default=os.environ.get("RAG_DEEPSEEK_MODEL_PATH"),
        help="Path to local DeepSeek-OCR model directory (defaults to RAG_DEEPSEEK_MODEL_PATH).",
    )
    parser.add_argument(
        "--cuda-devices",
        type=str,
        default=os.environ.get("RAG_DEEPSEEK_CUDA_DEVICES", "0"),
        help="CUDA_VISIBLE_DEVICES value when invoking DeepSeek (default: 0).",
    )

    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.deepseek_home is None:
        raise SystemExit("--deepseek-home or RAG_DEEPSEEK_HOME must be provided")

    pdf_path = args.pdf
    if not pdf_path.exists():
        raise SystemExit(f"PDF not found: {pdf_path}")

    runner = DeepseekLocalOCR(
        project_dir=args.deepseek_home,
        model_path=args.deepseek_model,
        default_prompt=args.prompt,
        cuda_devices=args.cuda_devices,
    )

    target_output_dir = args.output_dir / pdf_path.stem
    target_output_dir.mkdir(parents=True, exist_ok=True)

    results = runner.ocr_pdf(
        pdf_path,
        output_dir=target_output_dir,
        dpi=args.dpi,
        prompt=args.prompt,
    )

    if not results:
        print("No OCR results returned.")
        return 0

    page_numbers = _parse_pages(args.pages) if args.pages else None
    if page_numbers is not None:
        results = [r for r in results if r.page_number in page_numbers]

    if not results:
        print("No pages matched the requested selection.")
        return 0

    per_page_dir = target_output_dir
    per_page_dir.mkdir(parents=True, exist_ok=True)

    for page in results:
        page_path = per_page_dir / f"page-{page.page_number:03d}.md"
        with page_path.open("w", encoding="utf-8") as handle:
            handle.write(page.content)
        preview = page.content[:200].replace("\n", " ")
        print(
            f"Saved page {page.page_number} (chars={len(page.content)}) -> {page_path}\n"
            f"Preview: {preview}...\n"
        )

    aggregate_path = args.output_dir / (pdf_path.stem + ".md")
    with aggregate_path.open("w", encoding="utf-8") as handle:
        handle.write(f"# OCR Export: {pdf_path.name}\n\n")
        for page in results:
            handle.write(f"## Page {page.page_number}\n\n")
            handle.write(page.content)
            handle.write("\n\n")

    print(f"Aggregate markdown written to {aggregate_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
