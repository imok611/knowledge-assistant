# -*- coding: utf-8 -*-
"""
vector_store.py — Qdrant 向量库：入库 / 增量同步 / 检索链路

1. Qdrant 本地持久化：embedded 模式（默认，进程内持久化，无需 Docker）；
   也可配置 docker 模式连接 Qdrant 容器
2. 文档入库：bge-m3 向量化（Ollama /api/embed）+ 确定性 ID，可重复执行
3. 增量更新：按文件 mtime/size 检测新增/修改/删除，只同步变化部分，避免全库重建
4. 检索链路：向量召回 -> 相似度阈值过滤 -> bge-reranker-v2-m3 重排序 ->
   重排阈值过滤 -> 返回 top_k
"""
from __future__ import annotations

import hashlib
import json
import logging
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

import config
from config import (
    EMBEDDING_DIM,
    KB_REGISTRY_PATH,
    KB_ROOTS_PATH,
    OBSIDIAN_EXTS,
    OLLAMA_BASE_URL,
    OLLAMA_EMBEDDING_MODEL,
    OLLAMA_RERANK_MODEL,
    OLLAMA_TIMEOUT,
    QDRANT_COLLECTION,
    QDRANT_DISTANCE,
    QDRANT_HOST,
    QDRANT_MODE,
    QDRANT_PATH,
    QDRANT_PORT,
    RERANK_THRESHOLD,
    RETRIEVE_CANDIDATES,
    SIMILARITY_THRESHOLD,
    TOP_K,
)
from document_loader import parse_document, scan_folder, split_document

logger = logging.getLogger("kb.vector_store")


def ollama_embed(texts: List[str]) -> List[List[float]]:
    """调用 Ollama /api/embed 获取 bge-m3 向量（本地推理，无云端）。"""
    resp = httpx.post(
        f"{OLLAMA_BASE_URL}/api/embed",
        json={"model": OLLAMA_EMBEDDING_MODEL, "input": texts},
        timeout=OLLAMA_TIMEOUT,
    )
    resp.raise_for_status()
    embeddings = resp.json().get("embeddings") or []
    if len(embeddings) != len(texts):
        raise RuntimeError("Ollama embedding 返回数量与输入不一致")
    return embeddings


def ollama_rerank(query: str, documents: List[str]) -> List[float]:
    """调用 Ollama /api/rerank（bge-reranker-v2-m3），返回与 documents 一一对应的分数。

    注意：官方 Ollama 目前尚未实现 /api/rerank（0.32.x 返回 404），调用会失败，
    由 retrieve() 捕获后自动回退到向量相似度排序，不影响使用。
    """
    if not documents:
        return []
    resp = httpx.post(
        f"{OLLAMA_BASE_URL}/api/rerank",
        json={"model": OLLAMA_RERANK_MODEL, "query": query, "documents": documents},
        timeout=OLLAMA_TIMEOUT,
    )
    resp.raise_for_status()
    results = resp.json().get("results", [])
    scores = [0.0] * len(documents)
    for item in results:
        index = item.get("index")
        if index is not None and 0 <= index < len(documents):
            scores[index] = float(item.get("relevance_score", 0.0))
    return scores


class KnowledgeBase:
    """本地知识库：向量存储 + 增量同步 + 检索。"""

    def __init__(self) -> None:
        self.client = self._build_client()
        self.ensure_collection()

    # ------------------------------------------------------------------ #
    # Qdrant 基础设施
    # ------------------------------------------------------------------ #
    @staticmethod
    def _build_client() -> QdrantClient:
        if QDRANT_MODE == "docker":
            logger.info("连接 Qdrant 容器: %s:%s", QDRANT_HOST, QDRANT_PORT)
            return QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
        logger.info("使用 Qdrant embedded 模式，数据目录: %s", QDRANT_PATH)
        return QdrantClient(path=str(QDRANT_PATH))

    def ensure_collection(self) -> None:
        """集合不存在则创建（bge-m3 维度 1024，余弦距离）。"""
        if not self.client.collection_exists(QDRANT_COLLECTION):
            distance = qm.Distance.COSINE if QDRANT_DISTANCE == "Cosine" else qm.Distance.DOT
            self.client.create_collection(
                collection_name=QDRANT_COLLECTION,
                vectors_config=qm.VectorParams(size=EMBEDDING_DIM, distance=distance),
            )
            logger.info("已创建向量集合: %s", QDRANT_COLLECTION)

    def reset_collection(self) -> None:
        """删除并重建集合（全量重建用），之后调用 sync_all 重新入库。"""
        if self.client.collection_exists(QDRANT_COLLECTION):
            self.client.delete_collection(QDRANT_COLLECTION)
        self.ensure_collection()
        logger.info("已重置向量集合")

    def collection_info(self) -> Dict[str, Any]:
        try:
            info = self.client.get_collection(QDRANT_COLLECTION)
            return {"points_count": info.points_count, "status": str(info.status)}
        except Exception as exc:
            logger.warning("读取集合信息失败: %s", exc)
            return {"points_count": 0, "status": "unknown"}

    # ------------------------------------------------------------------ #
    # 单文档索引 / 删除
    # ------------------------------------------------------------------ #
    @staticmethod
    def _point_id(path: str, chunk_index: int):
        """确定性 ID：同一文件同一分块多次写入会覆盖而非重复。

        qdrant-client >= 1.12 要求点 ID 为 UUID 或整数，这里用 sha1 前 32 位
        构造确定性 UUID，保证幂等覆盖。
        """
        digest = hashlib.sha1(f"{path}::chunk::{chunk_index}".encode("utf-8")).hexdigest()
        return uuid.UUID(hex=digest[:32])

    def index_document(self, path: str | Path) -> int:
        """解析 -> 分块 -> 向量化 -> upsert。返回分块数；解析失败抛异常由上层处理。"""
        path = Path(path)
        text = parse_document(path)
        chunks = split_document(path, text)
        if not chunks:
            logger.warning("文档无有效文本，跳过: %s", path)
            return 0
        vectors = ollama_embed([c["text"] for c in chunks])
        points = [
            qm.PointStruct(
                id=self._point_id(str(path.resolve()), c["chunk_index"]),
                vector=vector,
                payload=c,
            )
            for c, vector in zip(chunks, vectors)
        ]
        # 分批写入，防止请求体过大
        for start in range(0, len(points), 64):
            self.client.upsert(
                collection_name=QDRANT_COLLECTION,
                points=points[start : start + 64],
            )
        logger.info("已索引 %d 个分块: %s", len(points), path)
        return len(points)

    def delete_document(self, path: str | Path) -> int:
        """删除某文件的所有分块（文件删除/修改时清理旧向量）。"""
        file_path = str(Path(path).resolve())
        flt = qm.Filter(
            must=[qm.FieldCondition(key="file_path", match=qm.MatchValue(value=file_path))]
        )
        count = self.client.count(
            collection_name=QDRANT_COLLECTION, count_filter=flt
        ).count
        if count:
            self.client.delete(
                collection_name=QDRANT_COLLECTION,
                points_selector=qm.FilterSelector(filter=flt),
            )
            logger.info("已删除 %d 个分块: %s", count, file_path)
        return count

    # ------------------------------------------------------------------ #
    # 检索链路（RAG Pipeline）
    # ------------------------------------------------------------------ #
    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        完整检索链路：
        向量召回 RETRIEVE_CANDIDATES -> 相似度阈值过滤 -> bge-reranker 重排序 ->
        重排阈值过滤 -> 返回 top_k 片段（含来源元数据）。
        """
        top_k = top_k or TOP_K
        query_vector = ollama_embed([query])[0]

        # 1) 向量召回 + 相似度阈值过滤
        hits = self.client.query_points(
            collection_name=QDRANT_COLLECTION,
            query=query_vector,
            limit=RETRIEVE_CANDIDATES,
            score_threshold=SIMILARITY_THRESHOLD or None,
            with_payload=True,
        ).points
        if not hits:
            return []
        hits.sort(key=lambda h: h.score, reverse=True)

        # 2) bge-reranker-v2-m3 重排序（Ollama 暂无 /api/rerank 时自动回退向量相似度）
        texts = [h.payload["text"] for h in hits]
        rerank_scores: Optional[List[float]] = None
        try:
            rerank_scores = ollama_rerank(query, texts)
        except Exception as exc:
            logger.warning("Reranker 调用失败，回退向量相似度排序: %s", exc)

        # 3) 重排阈值过滤 + top_k
        results: List[Dict[str, Any]] = []
        for index, hit in enumerate(hits):
            rerank = rerank_scores[index] if rerank_scores is not None else float(hit.score)
            if RERANK_THRESHOLD and rerank < RERANK_THRESHOLD:
                continue
            payload = dict(hit.payload or {})
            payload["similarity_score"] = round(float(hit.score), 4)
            payload["rerank_score"] = round(float(rerank), 4)
            results.append(payload)
        results.sort(key=lambda r: r["rerank_score"], reverse=True)
        return results[:top_k]

    # ------------------------------------------------------------------ #
    # 数据源登记（文件夹 / Obsidian Vault / 单文件）
    # ------------------------------------------------------------------ #
    def _load_roots(self) -> Dict[str, List[str]]:
        default = {"folders": [], "vaults": [], "files": []}
        if KB_ROOTS_PATH.exists():
            try:
                data = json.loads(KB_ROOTS_PATH.read_text(encoding="utf-8"))
                return {**default, **data}
            except Exception:
                logger.exception("读取数据源配置失败，按空处理")
        return default

    def _save_roots(self, roots: Dict[str, List[str]]) -> None:
        KB_ROOTS_PATH.write_text(
            json.dumps(roots, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def add_folder(self, folder: str | Path, vault: bool = False) -> None:
        """登记一个文件夹；vault=True 表示 Obsidian Vault（只读 .md）。"""
        roots = self._load_roots()
        key = "vaults" if vault else "folders"
        path = str(Path(folder).resolve())
        if path not in roots[key]:
            roots[key].append(path)
            self._save_roots(roots)
            logger.info("已登记%s: %s", "Obsidian Vault" if vault else "文件夹", path)

    def add_file(self, path: str | Path) -> None:
        """登记一个单文件（例如网页上传的文档）。"""
        roots = self._load_roots()
        p = str(Path(path).resolve())
        if p not in roots["files"]:
            roots["files"].append(p)
            self._save_roots(roots)
            logger.info("已登记单文件: %s", p)

    def remove_root(self, kind: str, path: str) -> None:
        """从登记中移除数据源（不删除磁盘文件）。"""
        roots = self._load_roots()
        if kind in roots and path in roots[kind]:
            roots[kind].remove(path)
            self._save_roots(roots)

    def list_roots(self) -> Dict[str, List[str]]:
        return self._load_roots()

    # ------------------------------------------------------------------ #
    # 增量同步（核心）
    # ------------------------------------------------------------------ #
    def _load_registry(self) -> Dict[str, Dict[str, Any]]:
        if KB_REGISTRY_PATH.exists():
            try:
                return json.loads(KB_REGISTRY_PATH.read_text(encoding="utf-8"))
            except Exception:
                logger.exception("读取注册表失败，按空注册表处理")
        return {}

    def _save_registry(self, registry: Dict[str, Dict[str, Any]]) -> None:
        KB_REGISTRY_PATH.write_text(
            json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @staticmethod
    def _snapshot(path: Path) -> Dict[str, Any]:
        stat = path.stat()
        return {"mtime": round(stat.st_mtime, 3), "size": stat.st_size}

    def sync_all(self) -> Dict[str, Any]:
        """增量同步：依据已登记数据源，只处理新增/修改/删除的文件。

        返回统计信息：{"added": n, "modified": n, "deleted": n, "skipped": n, "errors": [...]}
        """
        roots = self._load_roots()
        current: Dict[str, Dict[str, Any]] = {}

        for folder in roots["folders"]:
            for f in scan_folder(folder):
                current[str(f.resolve())] = self._snapshot(f)
        for vault in roots["vaults"]:
            for f in scan_folder(vault, exts=OBSIDIAN_EXTS):
                current[str(f.resolve())] = self._snapshot(f)
        for item in roots["files"]:
            p = Path(item)
            if p.exists():
                current[str(p.resolve())] = self._snapshot(p)

        registry = self._load_registry()
        stats: Dict[str, Any] = {
            "added": 0, "modified": 0, "deleted": 0, "skipped": 0, "errors": [],
        }

        # 1) 已删除文件：同步清理向量库，避免脏数据
        for path in list(registry.keys()):
            if path not in current:
                try:
                    self.delete_document(path)
                    stats["deleted"] += 1
                except Exception as exc:
                    logger.error("清理已删除文件向量失败: %s (%s)", path, exc)
                    stats["errors"].append(path)
                registry.pop(path, None)

        # 2) 新增 / 修改文件：重新切片入库（修改先清旧向量）
        for path, info in current.items():
            registered = registry.get(path)
            if registered is None:
                changed = True
            elif "error" in registered:  # 上次失败的文件：仅当 mtime 变化才重试
                changed = registered.get("mtime") != info["mtime"]
            else:
                changed = (
                    registered.get("mtime") != info["mtime"]
                    or registered.get("size") != info["size"]
                )
            if not changed:
                stats["skipped"] += 1
                continue
            try:
                if registered is not None:
                    self.delete_document(path)   # 修改：先清旧向量再入库
                    stats["modified"] += 1
                else:
                    stats["added"] += 1
                self.index_document(path)
                registry[path] = info
            except Exception as exc:
                logger.error("文档索引失败，跳过（后续 mtime 变化会重试）: %s (%s)", path, exc)
                registry[path] = {**info, "error": str(exc)}
                stats["errors"].append(path)

        self._save_registry(registry)
        return stats

    def registered_files(self) -> List[Dict[str, Any]]:
        """返回注册表中所有文件（含解析失败标记），供状态页展示。"""
        registry = self._load_registry()
        files = [{"path": k, **v} for k, v in registry.items()]
        files.sort(key=lambda x: x["path"])
        return files