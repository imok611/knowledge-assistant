# -*- coding: utf-8 -*-
"""
document_loader.py — 文档加载、解析与分块

职责：
1. 使用 unstructured 库解析 pdf / md / txt / docx（langchain-community >= 0.4
   已移除 UnstructuredLoader 封装，这里直接调用其底层库 unstructured 的
   partition 接口，行为等价）；失败时降级：md/txt 纯文本读取、pdf 用 pypdf、
   docx 用 python-docx
2. 损坏文件跳过并记日志，不崩溃程序
3. 扫描版 PDF 预留 PaddleOCR 扩展入口（config.OCR_FALLBACK_ENABLED）
4. 中文优化的 RecursiveCharacterTextSplitter 分块（chunk_size=512, overlap=80），
   保留元数据：file_name / file_path / chunk_index / modify_time
"""
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Set

from langchain_text_splitters import RecursiveCharacterTextSplitter

import config
from config import (
    CHUNK_OVERLAP,
    CHUNK_SEPARATORS,
    CHUNK_SIZE,
    OCR_FALLBACK_ENABLED,
    OCR_LANG,
    SUPPORTED_EXTS,
)

logger = logging.getLogger("kb.document_loader")

# 常见中文编码回退顺序，避免 md/txt 乱码
_ENCODINGS = ("utf-8", "gbk", "gb18030", "utf-16")


def _read_text_file(path: Path) -> str:
    """读取 .md / .txt：按常见中文编码依次尝试。"""
    for enc in _ENCODINGS:
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    logger.warning("文本编码识别失败，使用 replace 模式读取: %s", path)
    return path.read_text(encoding="utf-8", errors="replace")


def _parse_with_unstructured(path: Path) -> str:
    """使用 unstructured 库解析文档（pdf / md / txt / docx 统一入口）。

    langchain-community >= 0.4 移除了 UnstructuredLoader 封装，这里直接调用
    其底层库 unstructured.partition.auto.partition（即原 UnstructuredLoader
    的内部实现），行为一致。
    """
    from unstructured.partition.auto import partition

    elements = partition(filename=str(path), strategy="auto")
    return "\n\n".join(
        e.text for e in elements if getattr(e, "text", "") and e.text.strip()
    )


def _parse_pdf_fallback(path: Path) -> str:
    """pypdf 兜底：提取 PDF 文本层。"""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
    return "\n\n".join(pages)


def _parse_docx_fallback(path: Path) -> str:
    """python-docx 兜底：提取段落与表格文本。"""
    import docx

    document = docx.Document(str(path))
    parts = [p.text for p in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text for cell in row.cells))
    return "\n".join(parts)


def _parse_pdf_with_ocr(path: Path) -> str:
    """扫描版 PDF 的 OCR 扩展入口（预留 PaddleOCR）。

    启用方法：
      1) pip install paddleocr paddlepaddle
      2) config.OCR_FALLBACK_ENABLED = True
    注意：PaddleOCR 2.x 使用 ocr.ocr()，3.x 使用 ocr.predict()，
    此处做了简单兼容；若 API 有变动请按需调整本函数。
    """
    try:
        from paddleocr import PaddleOCR
    except ImportError:
        logger.warning("未安装 paddleocr，跳过 OCR 解析: %s", path)
        raise

    ocr = PaddleOCR(use_angle_cls=True, lang=OCR_LANG, show_log=False)
    texts: List[str] = []
    try:
        result = ocr.ocr(str(path), cls=True)          # PaddleOCR 2.x
    except TypeError:
        result = ocr.predict(str(path))               # PaddleOCR 3.x
    for page in result or []:
        if not page:
            continue
        for line in page:
            try:
                if isinstance(line, (list, tuple)) and len(line) >= 2:
                    texts.append(str(line[1][0]))
            except Exception:
                continue
    return "\n".join(texts)


def parse_document(path: str | Path) -> str:
    """解析单个文档返回全文。无法解析时抛异常，由上层捕获后跳过，不影响程序运行。"""
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTS:
        raise ValueError(f"不支持的文件类型: {ext}")

    # 1) 优先 unstructured（pdf/md/txt/docx 统一入口）
    try:
        text = _parse_with_unstructured(path)
        if text.strip():
            return text
    except Exception as exc:
        logger.warning("unstructured 解析失败(%s)，尝试降级解析: %s", exc, path)

    # 2) 降级解析
    if ext == ".pdf":
        text = _parse_pdf_fallback(path)
        if not text.strip() and OCR_FALLBACK_ENABLED:
            logger.info("PDF 无文本层，启用 PaddleOCR: %s", path)
            text = _parse_pdf_with_ocr(path)
        if not text.strip():
            logger.warning("PDF 无可提取文本（可能是扫描件，可在 config 开启 OCR）: %s", path)
        return text
    if ext == ".docx":
        return _parse_docx_fallback(path)
    if ext in (".md", ".txt"):
        return _read_text_file(path)
    raise ValueError(f"无法解析文档: {path}")


def split_document(path: str | Path, text: str) -> List[dict]:
    """中文优化分块，保留元数据：file_name / file_path / chunk_index / modify_time。"""
    if not text or not text.strip():
        return []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=CHUNK_SEPARATORS,
        length_function=len,
    )
    mtime = datetime.fromtimestamp(Path(path).stat().st_mtime).isoformat(timespec="seconds")
    chunks: List[dict] = []
    for index, piece in enumerate(splitter.split_text(text)):
        piece = piece.strip()
        if not piece:
            continue
        chunks.append(
            {
                "text": piece,
                "file_name": Path(path).name,
                "file_path": str(Path(path).resolve()),
                "chunk_index": index,
                "modify_time": mtime,
                "file_type": Path(path).suffix.lower().lstrip("."),
            }
        )
    return chunks


def scan_folder(folder: str | Path, exts: Optional[Set[str]] = None) -> List[Path]:
    """递归扫描文件夹内支持的文件。exts=None 时使用 SUPPORTED_EXTS。"""
    folder = Path(folder)
    if not folder.exists() or not folder.is_dir():
        logger.warning("文件夹不存在或不是目录: %s", folder)
        return []
    exts = exts or SUPPORTED_EXTS
    return [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in exts]