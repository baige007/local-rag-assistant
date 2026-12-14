# 本地私有知识库问答助手（RAG）

基于 Ollama + 本地量化大模型 + 自实现向量检索的**全离线**私有文档问答系统。数据不出本机。

## 环境

- Windows 10 / 11，Python 3.10+
- Ollama 已安装并运行（API 端口 **11434**）
- 硬件参考：16GB 内存 / 4GB 显存可流畅运行 4B 级模型

## 快速开始

**不需要 pip install 任何包**，只用 Python 标准库。

```powershell
cd local-kb-assistant

ollama pull qwen3:4b        # 对话模型 2.5GB
ollama pull bge-m3          # 嵌入模型 1.2GB（中文效果好；网络差可先用 nomic-embed-text 274MB）

python selftest.py          # 先自测，确认服务与逻辑正常
python ingest.py            # 文档入库
python ask.py               # 命令行问答
```

> 若提示连不上 Ollama，先双击桌面「Ollama 启动.cmd」。

## 全部脚本

| 文件 | 作用 |
|---|---|
| `vectorstore.py` | 轻量向量库：纯 Python 余弦相似度检索，向量与元数据存 JSON |
| `ollama_api.py` | Ollama HTTP 客户端（标准库实现，显式绕过系统代理） |
| `selftest.py` | 自测：服务连通、向量库检索、切分边界，不依赖嵌入模型 |
| `ingest.py` | 读取 `docs/` 下的 md/txt，切分后向量化写入向量库 |
| `ask.py` | 命令行问答，输出答案与来源 |
| `bench.py` | 性能实测：加载、预填充、TTFT、tok/s、显存占用 |
| `eval.py` | 有/无 RAG 的答案命中率对比 |
| `app.py` | Streamlit Web 界面（需 `pip install streamlit`） |
| `Modelfile` | 定制 `kb-assistant` 模型的系统提示与参数 |

## 常用命令

```powershell
python ingest.py --check          # 查看库状态（片段数、向量维度）
python ingest.py --append         # 追加入库（默认是全量重建）
python bench.py                   # 性能对比
python eval.py --limit 10         # 先跑 10 题试水
streamlit run app.py              # Web 界面
ollama create kb-assistant -f .\Modelfile
```

## 技术要点

- **切分策略**：先按空行分段，再聚合成 ≤500 字的块；超长段落硬切并保留 50 字重叠，避免语义被截断。
- **嵌入模型**：`bge-m3`（1024 维），中文语义检索效果明显好于通用英文模型。
- **检索**：余弦相似度 top-3，返回分数便于判断可信程度。实现在 `vectorstore.py`，用矩阵乘一次算出全部相似度。
- **抗幻觉**：Prompt 强制「资料未提及就直说」，temperature=0.3 降低随机性。
- **资源约束**：`num_ctx=4096`。本机可用显存仅 3.2GB，设成 8192 会溢出到内存并显著降速。

## 为什么不用 ChromaDB

实测过：`chromadb` 会拉进 onnxruntime 等数百 MB 依赖，在这台机器上装了 22 分钟仍未完成（pip 被系统代理拦，索引直接返回空）。而个人知识库通常只有几十到几千条向量，用纯 Python 算余弦相似度完全够用——42 条向量检索耗时约 10ms，零依赖，且每一行都看得懂。

如果文档规模涨到十万条以上，再换专业向量库。替换方式很简单——只要改 `vectorstore.py` 里的 `add()` 和 `search()` 两个方法，上层代码不用动：

```python
import chromadb

client = chromadb.PersistentClient(path="./data/chroma")
col = client.get_or_create_collection("kb", metadata={"hnsw:space": "cosine"})
col.add(ids=[...], embeddings=[...], documents=[...], metadatas=[...])
col.query(query_embeddings=[vec], n_results=3)
```

## 自己的文档怎么放

把 `.md` / `.txt` 文件放进 `docs/`，然后：

```powershell
python ingest.py
```

换文档后记得同步修改 `eval.py` 里的测试题（`QA` 列表），否则命中率没有意义。

## 常见问题

| 现象 | 解决 |
|---|---|
| 入库报连接失败 | 确认 Ollama 在运行：`curl.exe -s http://127.0.0.1:11434/api/version` |
| 回答很慢 | `ollama ps` 看是否 100% GPU；关掉浏览器等占内存程序 |
| 检索不相关 | 调小 chunk（300）或把 top-k 调到 5 |
| 换了嵌入模型后结果全乱 | 删除 `data/vector_store` 重新入库 |
| `kb-assistant` 不存在 | 先执行 `ollama create kb-assistant -f .\Modelfile` |
| `pip install` 卡住 | 本项目零依赖，不需要装包；要装 Streamlit 时先确认代理已关闭 |

## 目录

```
local-kb-assistant/
├── README.md
├── requirements.txt
├── Modelfile
├── docs/                   # 知识库原始文档
│   ├── guide.md
│   ├── ops.md
│   └── faq.md
├── data/vector_store/      # 向量库（运行后生成）
│   └── store.json
├── ollama_api.py
├── vectorstore.py
├── selftest.py
├── ingest.py
├── ask.py
├── bench.py
├── eval.py
└── app.py
```
