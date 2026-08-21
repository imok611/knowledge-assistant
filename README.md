# 个人私有知识库 Agent（知识检索智能体）

> GitHub 仓库：https://github.com/imok611/knowledge-assistant

基于 **LangGraph ReAct Agent** 的本地私有知识助手：把本地文档（PDF / Markdown / TXT / DOCX / Obsidian Vault）
变成可问答的个人知识库。所有模型通过 **Ollama 本地运行**（qwen2.5:3b + bge-m3 + bge-reranker-v2-m3），
不调用任何云端 API。

> 核心链路：用户问题 → Agent 自主思考 →（需要时多次）调用 knowledge_search 工具
> → Qdrant 向量召回 → bge-reranker 重排序 → 阈值过滤 → 综合回答 + 来源引用

---

## 一、项目结构

```text
knowledge-assistant/
├── config.py            # 全局配置：模型、分块、检索阈值、路径（所有参数集中于此）
├── document_loader.py   # 文档解析（UnstructuredLoader + 降级）+ 中文优化分块 + PaddleOCR 扩展入口
├── vector_store.py      # Qdrant 本地向量库：入库 / 增量同步 / 检索链路（召回-重排-过滤）
├── agent_graph.py       # LangGraph ReAct Agent：knowledge_search 工具 + 防幻觉提示词 + 引用
├── streamlit_app.py     # Streamlit Web UI：文档管理 / 对话 / 状态
├── requirements.txt     # 依赖清单
├── README.md            # 本文档
└── data/                # 运行时自动生成：qdrant 向量库 / sessions 会话 / 注册表 / 上传文档
```

---

## 二、功能特性

- ✅ 单文件上传、本地文件夹批量导入、**Obsidian Vault（.md）导入**
- ✅ **增量更新**：按文件修改时间检测新增/修改/删除，只同步变化部分，不做全库重建
- ✅ 中文优化分块（chunk_size=512，overlap=80），完整元数据（file_name / file_path / chunk_index / modify_time）
- ✅ 检索链路：向量召回 top-20 → bge-reranker-v2-m3 重排序 → 阈值过滤 → 最终 top-5
- ✅ **真正的 Agent**：自主决定是否检索、拆解复杂问题为多个子查询、多次调用检索工具
- ✅ 强防幻觉：检索不到明确回复「知识库中未找到相关内容」，禁止编造
- ✅ 来源引用：回答末尾附文档名 + 文件路径，UI 中可展开查看引用片段
- ✅ 会话记忆：多会话独立、持久化到本地 json，重启不丢失
- ✅ 损坏文件跳过并记日志，程序不崩溃

---

## 三、环境准备

### 1. 安装 Ollama 并拉取模型

```bash
# 安装 Ollama：https://ollama.com/download
ollama pull qwen2.5:3b
ollama pull bge-m3
ollama pull bge-reranker-v2-m3
```

说明：
- bge-m3（embedding）与 bge-reranker-v2-m3（重排序）均由 Ollama 本地提供，不走任何云端。
- **reranker 需要 Ollama >= 0.7.x**（支持 /api/rerank）。升级命令：`ollama update`。
- 对话模型默认 `qwen2.5:3b`（4GB 显存推荐）；显存充足（>8GB）可改用 `qwen2`（7B），
  修改 config.py 中 `OLLAMA_LLM_MODEL` 即可。
- 拉取模型后确认 Ollama 服务在运行：`ollama serve`（默认 http://localhost:11434）。

### 2. 安装依赖（Python 3.10+）

```bash
cd C:\Users\Administrator\Documents\ChatGPT\knowledge-assistant
python -m venv .venv
# Windows：
.venv\Scripts\activate
# Linux / macOS：
# source .venv/bin/activate

pip install -r requirements.txt
```

> 提示：unstructured 依赖较多，首次安装较慢属正常。若安装失败可尝试先装基础包
> `pip install unstructured`，再单独装 `pip install pypdf python-docx markdown`。

### 3. Qdrant（二选一，默认无需 Docker）

- **embedded 模式（默认）**：qdrant-client 进程内持久化，数据存 `data/qdrant`，无需额外服务。
- **docker 模式**（可选）：

```bash
docker run -d --name qdrant -p 6333:6333 \
  -v qdrant_storage:/qdrant/storage qdrant/qdrant
```

  然后修改 config.py：`QDRANT_MODE = "docker"`。

### 4. 启动

```bash
streamlit run streamlit_app.py
```

浏览器访问 http://localhost:8501

---

## 四、使用说明

1. **📚 文档管理页**
   - 上传文件：选择 pdf/md/txt/docx → 点击「上传并导入」
   - 文件夹导入：输入文件夹路径 → 如需 Obsidian Vault 勾选「这是 Obsidian Vault」→ 点击「添加并同步」
   - 可查看/移除已登记数据源；「重建索引」仅在需要全量重做时使用
2. **💬 对话页**：新建/切换/清空会话，输入问题即可问答；回答下方可展开引用片段
3. **⚙️ 状态页**：查看向量总数、已登记数据源、已索引文件清单、当前配置摘要

增量同步说明：应用启动或点击「添加并同步」时，会扫描全部已登记数据源，
与本地注册表（data/kb_registry.json）比对 **mtime + size**，只处理新增/修改/删除的文件。

---

## 五、参数调优说明（config.py）

| 参数 | 默认值 | 说明与调优建议 |
| --- | --- | --- |
| CHUNK_SIZE | 512 | 分块大小（字符）。文档较零散可调小（256），长文连贯知识可调大（768） |
| CHUNK_OVERLAP | 80 | 分块重叠，避免跨块信息断裂。一般取 chunk_size 的 10%-20% |
| RETRIEVE_CANDIDATES | 20 | 向量召回候选数（先召回再重排）。漏检时可增大 |
| TOP_K | 5 | 重排后最终进入 LLM 的片段数。回答太啰嗦可调小为 3 |
| SIMILARITY_THRESHOLD | 0.30 | 向量相似度阈值，低于直接丢弃；设 0 关闭。误召回多可上调 |
| RERANK_THRESHOLD | 0.50 | 重排分数阈值，低于过滤；设 0 关闭。回答不相关可上调 |
| OLLAMA_TEMPERATURE | 0.2 | 温度越低越保守、越少幻觉；追求发散可上调 |
| OLLAMA_NUM_CTX | 8192 | 上下文窗口。知识库大 / 问题复杂可增大（同时注意显存） |
| OCR_FALLBACK_ENABLED | False | 扫描版 PDF 是否启用 PaddleOCR 兜底 |
| AUTO_SYNC_ON_START | True | 应用启动时是否自动增量同步 |

调优口诀：**查不到 → 降低阈值 / 增大 RETRIEVE_CANDIDATES；结果不相关 → 提高阈值；回答太散 → 减小 TOP_K。**

---

## 六、扫描版 PDF（PaddleOCR 扩展入口）

本项目在 document_loader.py 中预留了 OCR 扩展入口 `_parse_pdf_with_ocr`：
1. 安装：`pip install paddleocr paddlepaddle`
2. 修改 config.py：`OCR_FALLBACK_ENABLED = True`
3. 当 PDF 无文本层时自动调用 OCR 识别。

> 注意：PaddleOCR 2.x 与 3.x API 略有差异（ocr() vs predict()），代码已做简单兼容，请按实际版本微调。

---

## 七、常见问题（FAQ）

- **无法连接 Ollama**：确认 `ollama serve` 在运行，或修改 config.py 的 `OLLAMA_BASE_URL`。
- **Reranker 报错 / 404**：Ollama 版本过低或未拉取模型。执行 `ollama pull bge-reranker-v2-m3` 并升级 Ollama 到 0.7+。
- **工具调用失败 / Agent 报错**：4GB 显存建议 `ollama pull qwen2.5:3b` 并修改 `OLLAMA_LLM_MODEL`；显存充足可换 `qwen2`。
- **中文乱码**：md/txt 已自动按 utf-8/gbk/gb18030 尝试解码；仍乱码请确认源文件编码。
- **向量库数据存在哪里**：默认 `data/qdrant`（embedded 模式）。删除该目录即清空向量库，重新同步即可。

---

## 八、技术栈

| 组件 | 选型 |
| --- | --- |
| Agent 框架 | LangGraph ReAct Agent（langgraph.prebuilt.create_react_agent） |
| LLM | Ollama qwen2.5:3b（本地，4GB 显存推荐；显存充足可换 qwen2 7B） |
| Embedding | Ollama bge-m3（本地，1024 维） |
| Reranker | Ollama bge-reranker-v2-m3（本地 /api/rerank） |
| 向量库 | Qdrant 本地模式（embedded 持久化 / docker） |
| 文档解析 | UnstructuredLoader（pdf/md/txt/docx）+ pypdf / python-docx 降级 |
| 前端 | Streamlit |