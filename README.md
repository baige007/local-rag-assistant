# 本地私有知识库问答助手（Local RAG Assistant）

基于 **Ollama + 本地量化大模型 + 自实现向量检索** 的全离线私有文档问答系统。数据不出本机，零第三方依赖。

> 面向 4GB 显存笔记本的完整 RAG 落地实践：从模型选型、文档切分、向量检索到效果评测，每一步都有实测数据支撑。

## 实测结果

在 i5-12500H / 16GB 内存 / RTX 3050 Laptop（3.2GB 可用显存）上完整跑通：

**RAG 效果对比**（自建 19 题评测集）

| 模式 | 答案命中率 |
|---|---|
| 无检索，直接问模型 | 26.3%（5/19） |
| 检索增强后回答 | **84.2%（16/19）** |
| 提升 | **+57.9 个百分点** |

**推理性能**（Ollama 原生返回值，非估算）

| 模型 | 加载 | 预填充 | 首字延迟 | 生成速度 |
|---|---|---|---|---|
| qwen3:4b | 5.65s | 252ms | 276ms | 22.5 tok/s |
| qwen3.5:4b | 8.74s | 856ms | 864ms | 22.8 tok/s |

> 结论：两者生成速度接近，但 3.5 版冷启动多 3.1 秒、预填充慢 3.4 倍，且多占 675MB 视觉编码器显存。纯文本 RAG 场景选 4B 纯文本模型更合适。

## 架构

```mermaid
flowchart LR
    subgraph offline[离线阶段 · 只执行一次]
        A[docs/*.md] --> B[切分 500字/重叠50]
        B --> C[bge-m3 向量化 1024维]
        C --> D[(向量库 store.json)]
    end
    subgraph online[在线阶段 · 每次提问]
        E[用户提问] --> F[bge-m3 向量化]
        F --> G[余弦相似度 top-3]
        G --> H[qwen3:4b 生成]
        H --> I[答案 + 来源]
    end
    D -.同一份数据.-> G
```

## 快速开始

不需要 `pip install` 任何包，只用 Python 标准库（`urllib` / `json` / `math`）。

```bash
# 1. 准备模型
ollama pull qwen3:4b        # 对话模型 2.5GB
ollama pull bge-m3          # 嵌入模型 1.2GB

# 2. 自检（验证服务连通、向量库逻辑、切分边界）
python selftest.py

# 3. 文档入库
python ingest.py

# 4. 开始问答
python ask.py
```

把 `.md` / `.txt` 放进 `local-kb-assistant/docs/` 即可换成自己的知识库。

## 项目结构

```
.
├── Ollama-RAG-执行计划.md      # 完整落地手册：环境、分阶段操作、简历文案、面试问答、踩坑记录
└── local-kb-assistant/
    ├── ollama_api.py           # Ollama HTTP 客户端（标准库实现，显式绕过系统代理）
    ├── vectorstore.py          # 向量库：余弦相似度 + JSON 持久化
    ├── ingest.py               # 文档切分与入库
    ├── ask.py                  # 命令行 RAG 问答
    ├── bench.py                # 性能实测（TTFT / tok/s / 显存分布）
    ├── eval.py                 # 有/无 RAG 命中率对比
    ├── selftest.py             # 自测
    ├── app.py                  # Streamlit Web 界面（可选）
    └── docs/                   # 示例知识库
```

## 技术要点

- **切分策略**：先按空行分段，再聚合成 ≤500 字的块；超长段落硬切并保留 50 字重叠，避免语义被截断。
- **嵌入模型**：`bge-m3`（1024 维），中文语义检索明显优于通用英文模型。
- **检索**：余弦相似度 top-3，返回分数便于判断可信度。
- **抗幻觉**：Prompt 强制「资料未提及就直说」，temperature=0.3 降低随机性。
- **资源约束**：`num_ctx=4096`。可用显存 3.2GB，设成 8192 会溢出并显著降速。
- **零依赖**：不依赖 ollama-python / chromadb / numpy。个人知识库几千条内，纯 Python 余弦相似度足够（11 条检索耗时约 2ms），且检索过程完全透明。

## 为什么不用向量数据库

评估过 ChromaDB，但它会拉进 onnxruntime 等数百 MB 依赖，在本机网络环境下安装 22 分钟仍未完成。个人知识库规模用纯 Python 实现完全够用，且每一行都可解释。

规模涨到十万条以上再换专业向量库 —— 只需重写 `vectorstore.py` 的 `add()` 与 `search()` 两个方法，上层代码无需改动。

## 工程踩坑（valuable）

1. **Ollama 桌面端白屏**：双显卡（Intel Xe + RTX 3050）下 WebView2 的 GPU 合成器崩溃。解法：`WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS=--disable-gpu`。
2. **服务端拉不起来**：环境里同时存在 `HTTPS_PROXY` 与 `https_proxy`，Windows 环境变量不区分大小写，构造子进程时抛重复键异常。
3. **pip 装不上任何包**：Windows 注册表中的系统代理指向失效端口，索引请求被吞。解法：代码内显式 `ProxyHandler({})` 绕过。
4. **模型下到 100% 却装不上**：代理链路损坏传输数据，导致 sha256 digest mismatch。解法：关闭代理直连。
5. **评测出现空答案**：qwen3 的思考链消耗 `num_predict` 预算，导致 `content` 为空。解法：评测时传 `think=False`。

## License

MIT
