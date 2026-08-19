# -*- coding: utf-8 -*-
"""
streamlit_app.py — 个人私有知识库 Agent 的 Web 交互界面

页面：
1. 💬 对话：会话新建/切换/清空，多轮问答，引用片段展示
2. 📚 文档管理：单文件上传、文件夹 / Obsidian Vault 导入、数据源管理、增量同步
3. ⚙️ 状态：向量规模、已登记文件、配置摘要

启动：streamlit run streamlit_app.py
"""
from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st

import config
from agent_graph import build_agent, run_agent
from vector_store import KnowledgeBase

logging.basicConfig(level=getattr(logging, config.LOG_LEVEL, logging.INFO))
logger = logging.getLogger("kb.app")

st.set_page_config(page_title="个人知识库 Agent", page_icon="📚", layout="wide")


# ---------------------------------------------------------------------------
# 单例（跨 Streamlit rerun 复用，避免重复初始化向量库 / Agent）
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="正在初始化向量库...")
def get_kb() -> KnowledgeBase:
    return KnowledgeBase()


@st.cache_resource(show_spinner="正在构建 Agent...")
def get_agent():
    return build_agent(get_kb())


# ---------------------------------------------------------------------------
# 会话记忆持久化（每个会话独立 json 文件，重启不丢失）
# ---------------------------------------------------------------------------
def _session_path(session_id: str) -> Path:
    return config.SESSION_DIR / f"{session_id}.json"


def list_sessions() -> List[Dict[str, Any]]:
    sessions = []
    for path in config.SESSION_DIR.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            sessions.append(
                {
                    "id": data.get("id", path.stem),
                    "title": data.get("title", "未命名会话"),
                    "updated_at": data.get("updated_at", 0.0),
                }
            )
        except Exception:
            continue
    sessions.sort(key=lambda s: s["updated_at"], reverse=True)
    return sessions


def load_session(session_id: str) -> List[Dict[str, Any]]:
    path = _session_path(session_id)
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8")).get("messages", [])
        except Exception:
            logger.exception("读取会话失败: %s", session_id)
    return []


def save_session(session_id: str, title: str, messages: List[Dict[str, Any]]) -> None:
    data = {
        "id": session_id,
        "title": title,
        "updated_at": datetime.now().timestamp(),
        "messages": messages[-config.MAX_SESSION_MESSAGES:],
    }
    _session_path(session_id).write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _title_of(messages: List[Dict[str, Any]]) -> str:
    for msg in messages:
        if msg["role"] == "user":
            return msg["content"][:20]
    return "新会话"


def _render_references(references: List[Dict[str, Any]]) -> None:
    """渲染回答对应的引用片段（文档名 + 路径 + 分数 + 片段内容）。"""
    if not references:
        st.caption("（本次回答未引用知识库片段）")
        return
    st.markdown("---")
    st.markdown("**📎 引用来源**")
    for ref in references:
        label = f"📄 {ref['file_name']} · 片段 {ref['chunk_index']}"
        with st.expander(label):
            st.caption(
                f"路径：{ref['file_path']} ｜ 向量相似度 {ref.get('similarity_score')} "
                f"｜ 重排分数 {ref.get('rerank_score')}"
            )
            st.write(ref.get("text", "")[:800])


# ---------------------------------------------------------------------------
# 会话状态初始化
# ---------------------------------------------------------------------------
if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex
    st.session_state.messages = []


# ---------------------------------------------------------------------------
# 侧边栏导航
# ---------------------------------------------------------------------------
page = st.sidebar.radio("导航", ["💬 对话", "📚 文档管理", "⚙️ 状态"])


# ===========================================================================
# 💬 对话页
# ===========================================================================
if page == "💬 对话":
    st.title("💬 知识问答")

    sessions = list_sessions()
    current_id = st.session_state.session_id
    # 确保当前会话一定在列表中（新建/未保存时会话）
    if not any(s["id"] == current_id for s in sessions):
        sessions = [{"id": current_id, "title": "当前新会话", "updated_at": 0.0}] + sessions
    labels = [f"{s['title']}  [{s['id'][:6]}]" for s in sessions]
    label_to_id = {label: s["id"] for label, s in zip(labels, sessions)}

    col_sel, col_new, col_clr = st.columns([4, 1, 1])
    with col_sel:
        index = next((i for i, s in enumerate(sessions) if s["id"] == current_id), 0)
        selected_label = st.selectbox("切换会话", labels, index=index, key="session_sel")
        selected_id = label_to_id.get(selected_label, current_id)
        if selected_id != current_id:
            st.session_state.session_id = selected_id
            st.session_state.messages = load_session(selected_id)
            st.rerun()
    with col_new:
        st.write("")
        if st.button("➕ 新建对话", use_container_width=True):
            st.session_state.session_id = uuid.uuid4().hex
            st.session_state.messages = []
            st.rerun()
    with col_clr:
        st.write("")
        if st.button("🗑 清空当前", use_container_width=True):
            st.session_state.messages = []
            save_session(
                st.session_state.session_id,
                _title_of(st.session_state.messages),
                st.session_state.messages,
            )
            st.rerun()

    # 历史消息
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("references"):
                _render_references(msg["references"])

    # 用户输入
    prompt = st.chat_input("输入你的问题…")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        try:
            agent = get_agent()
            with st.chat_message("assistant"):
                with st.spinner("Agent 思考中…"):
                    result = run_agent(
                        agent,
                        st.session_state.session_id,
                        st.session_state.messages[:-1],
                        prompt,
                    )
                st.markdown(result["answer"])
                _render_references(result["references"])
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "references": result["references"],
                }
            )
            save_session(
                st.session_state.session_id,
                _title_of(st.session_state.messages),
                st.session_state.messages,
            )
        except Exception as exc:
            logger.exception("问答失败")
            st.error(f"请求失败：{exc}")
            st.session_state.messages.pop()   # 移除本轮问题，便于重试
            st.rerun()


# ===========================================================================
# 📚 文档管理页
# ===========================================================================
elif page == "📚 文档管理":
    st.title("📚 文档管理")
    kb = get_kb()

    # 启动时自动增量同步一次（仅检测新增/修改/删除，不全量重建）
    if config.AUTO_SYNC_ON_START and not st.session_state.get("auto_synced", False):
        with st.spinner("启动增量同步中…"):
            stats = kb.sync_all()
            st.session_state["auto_synced"] = True
            logger.info("启动同步完成: %s", stats)

    with st.container(border=True):
        st.subheader("📄 单文件上传")
        uploaded = st.file_uploader(
            "支持 pdf / md / txt / docx（可多选）",
            type=["pdf", "md", "txt", "docx"],
            accept_multiple_files=True,
        )
        if st.button("上传并导入", type="primary"):
            if not uploaded:
                st.warning("请先选择文件")
            else:
                saved, failed = [], []
                for file in uploaded:
                    target = config.DOC_STORAGE_DIR / file.name
                    try:
                        target.write_bytes(file.getbuffer())
                        kb.add_file(target)
                        saved.append(file.name)
                    except Exception as exc:
                        failed.append(f"{file.name}: {exc}")
                if saved:
                    st.success(f"已保存 {len(saved)} 个文件，正在同步…")
                if failed:
                    st.error("上传失败：" + "；".join(failed))
                stats = kb.sync_all()
                st.toast(f"同步完成：新增 {stats['added']} / 修改 {stats['modified']} / 删除 {stats['deleted']}")
                st.rerun()

    with st.container(border=True):
        st.subheader("🗂 文件夹 / Obsidian Vault 导入")
        folder_path = st.text_input(
            "文件夹路径", placeholder="例如 D:\\Notes 或 D:\\Obsidian\\MyVault"
        )
        is_vault = st.checkbox("这是 Obsidian Vault（仅读取 .md 笔记）")
        if st.button("添加并同步", type="primary"):
            target = Path(folder_path.strip())
            if not target.exists() or not target.is_dir():
                st.error(f"路径不存在或不是文件夹：{folder_path}")
            else:
                kb.add_folder(target, vault=is_vault)
                stats = kb.sync_all()
                st.success(
                    f"同步完成：新增 {stats['added']} / 修改 {stats['modified']} / "
                    f"删除 {stats['deleted']} / 跳过 {stats['skipped']}"
                )
                st.rerun()

    with st.container(border=True):
        st.subheader("🗃 已登记数据源")
        roots = kb.list_roots()
        if not any(roots.values()):
            st.info("暂无数据源，请先上传文件或添加文件夹")
        for kind, label in (("folders", "文件夹"), ("vaults", "Obsidian Vault"), ("files", "单文件")):
            for item in roots[kind]:
                c1, c2 = st.columns([5, 1])
                c1.write(f"{label}：{item}")
                if c2.button("移除", key=f"rm_{kind}_{item}"):
                    kb.remove_root(kind, item)
                    kb.sync_all()
                    st.rerun()

    with st.container(border=True):
        st.subheader("🔄 全量重建索引")
        st.caption("删除向量集合并依据已登记数据源重新入库（耗时较长，一般无需使用）")
        if st.button("重建索引", type="secondary"):
            with st.spinner("全量重建中…"):
                kb.reset_collection()
                stats = kb.sync_all()
            st.success(f"重建完成：新增 {stats['added']} / 修改 {stats['modified']} / 删除 {stats['deleted']}")
            st.rerun()


# ===========================================================================
# ⚙️ 状态页
# ===========================================================================
else:
    st.title("⚙️ 知识库状态")
    kb = get_kb()
    info = kb.collection_info()
    roots = kb.list_roots()
    files = kb.registered_files()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("向量总数", info.get("points_count", 0))
    c2.metric("已登记文件夹", len(roots["folders"]))
    c3.metric("Obsidian Vault", len(roots["vaults"]))
    c4.metric("已索引文件", len(files))

    with st.expander("📄 已索引文件清单"):
        if not files:
            st.write("（空）")
        for f in files:
            flag = "⚠️ " if "error" in f else ""
            st.write(f"{flag}{f['path']}  mtime={f.get('mtime')}  size={f.get('size')}")
            if "error" in f:
                st.caption(f"错误：{f['error']}")

    with st.expander("⚙️ 当前配置摘要"):
        keys = [
            "OLLAMA_LLM_MODEL",
            "OLLAMA_EMBEDDING_MODEL",
            "OLLAMA_RERANK_MODEL",
            "QDRANT_MODE",
            "QDRANT_COLLECTION",
            "CHUNK_SIZE",
            "CHUNK_OVERLAP",
            "RETRIEVE_CANDIDATES",
            "TOP_K",
            "SIMILARITY_THRESHOLD",
            "RERANK_THRESHOLD",
            "OCR_FALLBACK_ENABLED",
        ]
        st.json({k: getattr(config, k) for k in keys})
