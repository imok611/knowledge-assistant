# -*- coding: utf-8 -*-
"""
streamlit_app.py — 个人私有知识库 Agent 的 Web 交互界面

页面：
1. 对话：会话新建/切换/清空，多轮问答，引用片段展示，starter 建议
2. 文档管理：单文件上传、文件夹 / Obsidian Vault 导入、数据源管理、增量同步
3. 状态：向量规模、已登记文件、Ollama 状态、配置摘要

启动：streamlit run streamlit_app.py
"""
from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import httpx
import streamlit as st

import config
from agent_graph import build_agent, run_agent
from vector_store import KnowledgeBase

logging.basicConfig(level=getattr(logging, config.LOG_LEVEL, logging.INFO))
logger = logging.getLogger("kb.app")

st.set_page_config(
    page_title="个人知识库助手",
    page_icon=":material/auto_stories:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# 全局样式：渐变背景 + 圆角卡片
# ---------------------------------------------------------------------------
_CSS = """
<style>
.stApp {
    background:
        radial-gradient(1200px 600px at 8% -10%, rgba(79,70,229,0.07), transparent 60%),
        radial-gradient(900px 500px at 110% 5%, rgba(124,58,237,0.06), transparent 55%),
        linear-gradient(180deg, #fbfcfe 0%, #f4f6fb 100%);
}
[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.88);
    border-right: 1px solid rgba(226,232,240,0.9);
}
#MainMenu, footer, [data-testid="stHeader"] { visibility: hidden; }
[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255,255,255,0.80);
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    box-shadow: 0 1px 3px rgba(15,23,42,0.05);
}
[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 0.7rem 1rem;
    box-shadow: 0 1px 2px rgba(15,23,42,0.04);
}
[data-testid="stChatMessageContent"] { line-height: 1.7; }
[data-testid="stChatMessage"] { padding: 0.3rem 0.2rem; }
.kb-title { font-size: 1.85rem; font-weight: 700; letter-spacing: -0.02em; margin-bottom: 0.1rem; }
.kb-sub { color: #64748b; font-size: 0.92rem; margin-bottom: 0.6rem; }
</style>
"""
st.markdown(_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# 单例（跨 rerun 复用）
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="正在初始化向量库...")
def get_kb() -> KnowledgeBase:
    return KnowledgeBase()


@st.cache_resource(show_spinner="正在构建 Agent...")
def get_agent():
    return build_agent(get_kb())


@st.cache_data(ttl=10)
def _ollama_online() -> bool:
    try:
        resp = httpx.get(f"{config.OLLAMA_BASE_URL}/api/version", timeout=3)
        return resp.status_code == 200
    except Exception:
        return False


# ---------------------------------------------------------------------------
# 会话记忆持久化（每个会话独立 json）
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
    """渲染回答对应的引用片段（文档名 + 路径 + 分数 + 内容）。"""
    if not references:
        st.caption("（本次回答未引用知识库片段）")
        return
    st.markdown("#### :material/link: 引用来源")
    for ref in references:
        label = f"{ref['file_name']} · 片段 {ref['chunk_index']}"
        with st.expander(label, icon=":material/description:"):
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
# 侧边栏
# ---------------------------------------------------------------------------
def _session_manager_ui() -> None:
    """侧边栏会话管理：切换 / 新建 / 清空。"""
    sessions = list_sessions()
    current_id = st.session_state.session_id
    if not any(s["id"] == current_id for s in sessions):
        sessions = [{"id": current_id, "title": "当前新会话", "updated_at": 0.0}] + sessions
    labels = [f"{s['title']}  [{s['id'][:6]}]" for s in sessions]
    label_to_id = {label: s["id"] for label, s in zip(labels, sessions)}
    index = next((i for i, s in enumerate(sessions) if s["id"] == current_id), 0)

    selected = st.selectbox("切换会话", labels, index=index, key="session_sel")
    selected_id = label_to_id.get(selected, current_id)
    if selected_id != current_id:
        st.session_state.session_id = selected_id
        st.session_state.messages = load_session(selected_id)
        st.rerun()

    c1, c2 = st.columns(2)
    if c1.button(":material/add: 新建", key="btn_new"):
        st.session_state.session_id = uuid.uuid4().hex
        st.session_state.messages = []
        st.rerun()
    if c2.button(":material/delete_sweep: 清空", key="btn_clear"):
        st.session_state.messages = []
        save_session(
            st.session_state.session_id,
            _title_of(st.session_state.messages),
            st.session_state.messages,
        )
        st.rerun()


_NAV = {
    "对话": ":material/forum:",
    "文档管理": ":material/folder_open:",
    "状态": ":material/query_stats:",
}

with st.sidebar:
    st.markdown("#### :material/auto_stories: 个人知识库")
    st.caption("本地私有知识 Agent · 模型全在本机")
    st.space("small")
    page = st.radio(
        "导航",
        list(_NAV),
        format_func=lambda k: f"{_NAV[k]} {k}",
        label_visibility="collapsed",
    )
    st.space("small")
    if page == "对话":
        _session_manager_ui()
    st.space("large")
    if _ollama_online():
        st.badge("Ollama 在线", icon=":material/check_circle:", color="green")
    else:
        st.badge("Ollama 离线", icon=":material/error:", color="red")
    st.caption("qwen2.5:3b · bge-m3 · Qdrant 本地")


def _handle_question(question: str) -> None:
    """处理一轮问答：追加消息 -> 调用 Agent -> 展示回答与引用 -> 持久化。"""
    question = (question or "").strip()
    if not question:
        return
    st.session_state.setdefault("messages", [])
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(question)

    try:
        agent = get_agent()
        with st.chat_message("assistant", avatar=":material/auto_stories:"):
            with st.spinner("Agent 思考中…"):
                result = run_agent(
                    agent,
                    st.session_state.session_id,
                    st.session_state.messages[:-1],
                    question,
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
        st.error(f"请求失败：{exc}", icon=":material/error:")
        st.session_state.messages.pop()

    st.rerun()


# ===========================================================================
# 对话页
# ===========================================================================
if page == "对话":
    st.markdown('<div class="kb-title">:material/forum: 知识问答</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="kb-sub">基于你的本地文档回答；检索不到时会如实说明，绝不编造</div>',
        unsafe_allow_html=True,
    )
    st.space("small")

    # 首次进入：展示建议问题
    if not st.session_state.get("messages"):
        starters = {
            ":material/manage_search: 报销流程是什么？": "报销流程是什么？",
            ":material/summarize: 知识库里有哪些内容？": "知识库里有哪些内容？请概括说明。",
            ":material/help: 告诉我知识库的使用方法": "这个知识库怎么用？",
        }
        picked = st.pills(
            "开始提问",
            list(starters.keys()),
            label_visibility="collapsed",
            key="starter_pills",
        )
        if picked:
            _handle_question(starters[picked])
    else:
        # 历史消息
        for msg in st.session_state.messages:
            avatar = ":material/person:" if msg["role"] == "user" else ":material/auto_stories:"
            with st.chat_message(msg["role"], avatar=avatar):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("references"):
                    _render_references(msg["references"])

    prompt = st.chat_input("向你的知识库提问…", submit_mode="disable", key="chat_input")
    if prompt:
        _handle_question(prompt)


# ===========================================================================
# 文档管理页
# ===========================================================================
elif page == "文档管理":
    st.markdown('<div class="kb-title">:material/folder_open: 文档管理</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="kb-sub">导入你的文档：pdf / md / txt / docx，或整个文件夹（含 Obsidian Vault）</div>',
        unsafe_allow_html=True,
    )
    st.space("small")
    kb = get_kb()

    # 启动时自动增量同步一次
    if config.AUTO_SYNC_ON_START and not st.session_state.get("auto_synced", False):
        with st.spinner("启动增量同步中…"):
            stats = kb.sync_all()
            st.session_state["auto_synced"] = True
            logger.info("启动同步完成: %s", stats)

    with st.container(border=True):
        st.markdown("##### :material/upload_file: 单文件上传")
        uploaded = st.file_uploader(
            "支持 pdf / md / txt / docx（可多选）",
            type=["pdf", "md", "txt", "docx"],
            accept_multiple_files=True,
        )
        if st.button(":material/upload: 上传并导入", type="primary"):
            if not uploaded:
                st.warning("请先选择文件", icon=":material/warning:")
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
                    st.success(f"已保存 {len(saved)} 个文件，正在同步…", icon=":material/check_circle:")
                if failed:
                    st.error("上传失败：" + "；".join(failed), icon=":material/error:")
                stats = kb.sync_all()
                st.toast(f"同步完成：新增 {stats['added']} / 修改 {stats['modified']} / 删除 {stats['deleted']}")
                st.rerun()

    with st.container(border=True):
        st.markdown("##### :material/create_new_folder: 文件夹 / Obsidian Vault 导入")
        folder_path = st.text_input(
            "文件夹路径", placeholder="例如 D:\\Notes 或 D:\\Obsidian\\MyVault"
        )
        is_vault = st.checkbox("这是 Obsidian Vault（仅读取 .md 笔记）")
        if st.button(":material/sync: 添加并同步", type="primary"):
            target = Path(folder_path.strip())
            if not target.exists() or not target.is_dir():
                st.error(f"路径不存在或不是文件夹：{folder_path}", icon=":material/error:")
            else:
                kb.add_folder(target, vault=is_vault)
                stats = kb.sync_all()
                st.success(
                    f"同步完成：新增 {stats['added']} / 修改 {stats['modified']} / "
                    f"删除 {stats['deleted']} / 跳过 {stats['skipped']}",
                    icon=":material/check_circle:",
                )
                st.rerun()

    with st.container(border=True):
        st.markdown("##### :material/archive: 已登记数据源")
        roots = kb.list_roots()
        if not any(roots.values()):
            st.info("暂无数据源，请先上传文件或添加文件夹", icon=":material/info:")
        for kind, label in (("folders", "文件夹"), ("vaults", "Obsidian Vault"), ("files", "单文件")):
            for item in roots[kind]:
                c1, c2 = st.columns([5, 1])
                c1.write(f"{label}：`{item}`")
                if c2.button(":material/close: 移除", key=f"rm_{kind}_{item}"):
                    kb.remove_root(kind, item)
                    kb.sync_all()
                    st.rerun()

    with st.container(border=True):
        st.markdown("##### :material/restart_alt: 全量重建索引")
        st.caption("删除向量集合并依据已登记数据源重新入库（耗时较长，一般无需使用）")

        @st.dialog("重建索引")
        def rebuild_dialog(kb: KnowledgeBase) -> None:
            st.warning("将删除全部向量并重新入库，耗时较长。确定继续？", icon=":material/warning:")
            c1, c2 = st.columns(2)
            if c1.button("确认重建", type="primary"):
                with st.spinner("全量重建中…"):
                    kb.reset_collection()
                    stats = kb.sync_all()
                st.success(
                    f"重建完成：新增 {stats['added']} / 修改 {stats['modified']} / 删除 {stats['deleted']}",
                    icon=":material/check_circle:",
                )
                st.rerun()
            if c2.button("取消"):
                st.rerun()

        if st.button(":material/restart_alt: 重建索引", type="secondary"):
            rebuild_dialog(kb)


# ===========================================================================
# 状态页
# ===========================================================================
else:
    st.markdown('<div class="kb-title">:material/query_stats: 知识库状态</div>', unsafe_allow_html=True)
    st.markdown('<div class="kb-sub">向量规模、数据源与运行状态一览</div>', unsafe_allow_html=True)
    st.space("small")
    kb = get_kb()
    info = kb.collection_info()
    roots = kb.list_roots()
    files = kb.registered_files()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("向量总数", info.get("points_count", 0))
    with c2:
        st.metric("已登记文件夹", len(roots["folders"]))
    with c3:
        st.metric("Obsidian Vault", len(roots["vaults"]))
    with c4:
        st.metric("已索引文件", len(files))

    st.space("small")
    if _ollama_online():
        st.badge("Ollama 服务正常", icon=":material/check_circle:", color="green")
    else:
        st.badge("Ollama 服务离线", icon=":material/error:", color="red")

    st.space("small")
    with st.expander(":material/description: 已索引文件清单", icon=":material/description:"):
        if not files:
            st.write("（空）")
        for f in files:
            flag = "⚠️ " if "error" in f else ""
            st.write(f"{flag}`{f['path']}`  mtime={f.get('mtime')}  size={f.get('size')}")
            if "error" in f:
                st.caption(f"错误：{f['error']}")

    with st.expander(":material/tune: 当前配置摘要", icon=":material/tune:"):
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