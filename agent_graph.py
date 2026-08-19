# -*- coding: utf-8 -*-
"""
agent_graph.py — LangGraph ReAct Agent（核心智能逻辑）

1. 基于 langgraph.prebuilt.create_react_agent 构建（官方 ReAct Agent，非旧版 AgentExecutor）
2. knowledge_search 工具：由模型自主决定是否调用、何时调用、调用几次
   - 通用常识问题：直接回答，不调用检索
   - 复杂问题：自动拆解为多个子查询，多次调用检索工具再综合回答
3. 强防幻觉系统提示词：检索不到必须明确回复"知识库中未找到相关内容"
4. 回答引用来源：文档名称 + 文件路径
5. 会话记忆：历史消息随每次调用传入，按 session_id 独立存储
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, List

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent

import config
from config import (
    OLLAMA_BASE_URL,
    OLLAMA_LLM_MODEL,
    OLLAMA_NUM_CTX,
    OLLAMA_TEMPERATURE,
    OLLAMA_TIMEOUT,
)
from vector_store import KnowledgeBase

logger = logging.getLogger("kb.agent")

# 系统提示词：工具调用纪律 + 防幻觉 + 来源引用 + 多轮对话
SYSTEM_PROMPT = """你是「个人私有知识库助手」，运行在用户本机，基于用户私有知识库回答问题。

【工具调用纪律】
1. 只有问题涉及私有知识（个人文档、笔记、Obsidian 库、档案等）时，才调用 knowledge_search。
2. 通用常识问题（例如"什么是机器学习"、天气、编程语言基础等）直接回答，绝不调用检索工具。
3. 复杂问题：把问题拆解成多个相互独立的子问题/关键词，分别调用 knowledge_search 多次检索，
   再综合所有检索结果回答。宁可多检索一次，也不要漏掉关键信息。

【防幻觉（最高优先级）】
4. 所有涉及知识库内容的回答必须严格基于 knowledge_search 返回的片段，禁止编造、猜测，
   禁止用模型自身记忆冒充知识库内容。
5. 如果检索结果为空、或片段中没有与问题对应的信息，必须明确回答："知识库中未找到相关内容"。
6. 不要因为检索片段缺少某部分就自行补充虚构细节；缺失就明说缺失。

【来源引用】
7. 每条回答末尾列出引用的来源，格式：[文档名](文件路径)。
8. 回答中引用具体数字、结论、定义时，在句末标注来源文件名。

【多轮对话】
9. 结合历史对话理解当前问题；用户追问时基于知识库回答，不得凭记忆编造。
"""


def _build_llm() -> ChatOllama:
    """构建本地 Ollama 对话模型（qwen2，纯本地推理）。"""
    return ChatOllama(
        model=OLLAMA_LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=OLLAMA_TEMPERATURE,
        num_ctx=OLLAMA_NUM_CTX,
        timeout=OLLAMA_TIMEOUT,
    )


def build_agent(kb: KnowledgeBase):
    """构建 LangGraph ReAct Agent：LLM + knowledge_search 工具 + 系统提示词。"""
    llm = _build_llm()

    @tool
    def knowledge_search(query: str) -> str:
        """在用户私有知识库中检索与 query 最相关的片段，返回 JSON 数组。

        每项包含：text(片段内容)、file_name(文档名)、file_path(文件路径)、
        chunk_index(片段序号)、similarity_score(向量相似度)、rerank_score(重排分数)。
        如果没有任何相关片段，返回字符串：知识库中未找到相关内容。

        用法示例：
        - query="公司报销流程是什么"
        - query="2024年家庭旅行计划 预算"
        - query="Obsidian 笔记里关于 Python 异步的内容"
        """
        hits = kb.retrieve(query)
        if not hits:
            return "知识库中未找到相关内容"
        return json.dumps(hits, ensure_ascii=False)

    # create_react_agent：官方推荐的 LangGraph ReAct Agent（工具循环由框架自动完成）
    return create_react_agent(model=llm, tools=[knowledge_search], prompt=SYSTEM_PROMPT)


def _extract_references(messages: List[Any]) -> List[Dict[str, Any]]:
    """从 Agent 执行轨迹中提取所有 knowledge_search 的检索结果，供前端展示引用片段。"""
    seen, refs = set(), []
    for message in messages:
        if getattr(message, "name", None) != "knowledge_search":
            continue
        if not isinstance(getattr(message, "content", None), str):
            continue
        try:
            data = json.loads(message.content)
        except Exception:
            continue
        if not isinstance(data, list):
            continue
        for item in data:
            key = (item.get("file_path"), item.get("chunk_index"))
            if key in seen:
                continue
            seen.add(key)
            refs.append(item)
    return refs


def run_agent(
    agent,
    session_id: str,
    history: List[Dict[str, str]],
    question: str,
) -> Dict[str, Any]:
    """执行一轮对话，返回 {"answer": str, "references": [...]}。

    history: 该会话的历史消息（不含本轮），每项 {"role": "user"/"assistant", "content": ...}
    """
    messages: List[Any] = []
    for msg in history[-config.MAX_HISTORY_TURNS * 2 :]:
        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            messages.append(AIMessage(content=msg["content"]))
    messages.append(HumanMessage(content=question))

    try:
        result = agent.invoke(
            {"messages": messages},
            config={"configurable": {"thread_id": session_id}},
        )
        last = result["messages"][-1]
        content = last.content
        answer = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
        references = _extract_references(result["messages"])
        return {"answer": answer, "references": references}
    except Exception as exc:
        # Agent 失败（模型工具调用格式异常、Ollama 未启动等）时降级为普通对话，保证可用
        logger.exception("Agent 执行失败，降级为普通对话")
        try:
            llm = _build_llm()
            resp = llm.invoke(messages)
            answer = resp.content if isinstance(resp.content, str) else json.dumps(resp.content, ensure_ascii=False)
        except Exception as fallback_exc:
            answer = f"服务异常：{fallback_exc}"
        return {"answer": answer, "references": []}
