# -*- coding: utf-8 -*-
"""
config.py — 全局配置中心

所有可调参数集中于此文件，修改后重启应用生效。
分块大小、top_k、reranker 阈值、相似度阈值等全部在此配置。
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# 基础路径
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent          # 项目根目录
DATA_DIR = BASE_DIR / "data"                        # 数据目录：向量库 / 会话 / 注册表
DOC_STORAGE_DIR = DATA_DIR / "documents"            # 网页上传的文档存放目录
SESSION_DIR = DATA_DIR / "sessions"                 # 会话记忆（每个会话独立 json）
KB_REGISTRY_PATH = DATA_DIR / "kb_registry.json"    # 文件索引注册表（增量更新检测用）
KB_ROOTS_PATH = DATA_DIR / "kb_roots.json"          # 已登记的数据源（文件夹/Vault/单文件）

for _dir in (DATA_DIR, DOC_STORAGE_DIR, SESSION_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Ollama 本地模型（全部本地运行，禁止任何云端 API）
# ---------------------------------------------------------------------------
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_LLM_MODEL = "qwen2.5:3b"             # 对话模型（4GB 显存推荐 qwen2.5:3b；显存充足可换 qwen2 7B）
OLLAMA_EMBEDDING_MODEL = "bge-m3"           # Embedding 模型
OLLAMA_RERANK_MODEL = "bge-reranker-v2-m3"  # 重排序模型（Ollama >= 0.7.x 支持 /api/rerank）
OLLAMA_NUM_CTX = 8192                       # 上下文窗口（token）
OLLAMA_TEMPERATURE = 0.2                    # 温度越低越保守，减少幻觉
OLLAMA_TIMEOUT = 120                        # 请求超时（秒）

# ---------------------------------------------------------------------------
# Qdrant 向量库（本地模式）
# ---------------------------------------------------------------------------
QDRANT_MODE = "embedded"    # embedded=进程内持久化(默认,无需Docker)；docker=连接容器
QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
QDRANT_PATH = DATA_DIR / "qdrant"           # embedded 模式数据目录
QDRANT_COLLECTION = "personal_kb"
EMBEDDING_DIM = 1024                        # bge-m3 向量维度
QDRANT_DISTANCE = "Cosine"                  # 距离度量

# ---------------------------------------------------------------------------
# 文本分块（中文优化）
# ---------------------------------------------------------------------------
CHUNK_SIZE = 512            # 分块大小（字符数）
CHUNK_OVERLAP = 80          # 分块重叠（字符数）
CHUNK_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]

# ---------------------------------------------------------------------------
# 检索链路参数（调优重点）
# ---------------------------------------------------------------------------
RETRIEVE_CANDIDATES = 20    # 向量召回候选数（先召回再重排，通常 > TOP_K）
TOP_K = 5                   # 重排后最终返回给 LLM 的片段数
SIMILARITY_THRESHOLD = 0.30 # 向量相似度阈值，低于则直接丢弃（0=关闭）
RERANK_THRESHOLD = 0.50     # 重排分数阈值，低于则过滤（0=关闭）
MAX_CONTEXT_CHARS = 3000    # 拼入提示词的片段最大总字符数（防超长，保留备用）

# ---------------------------------------------------------------------------
# 会话记忆
# ---------------------------------------------------------------------------
MAX_HISTORY_TURNS = 10      # 保留最近 N 轮对话作为上下文
MAX_SESSION_MESSAGES = 50   # 会话文件最多保存的消息条数

# ---------------------------------------------------------------------------
# 文档摄入
# ---------------------------------------------------------------------------
SUPPORTED_EXTS = {".pdf", ".md", ".txt", ".docx"}
OBSIDIAN_EXTS = {".md"}             # Obsidian Vault 只读取 .md 笔记
OCR_FALLBACK_ENABLED = False        # 扫描版 PDF 是否启用 PaddleOCR 兜底
OCR_LANG = "ch"                     # PaddleOCR 语言
AUTO_SYNC_ON_START = True           # 应用启动时自动增量同步一次

# ---------------------------------------------------------------------------
# 日志
# ---------------------------------------------------------------------------
LOG_LEVEL = "INFO"