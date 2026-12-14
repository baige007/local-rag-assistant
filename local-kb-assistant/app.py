"""阶段 8：Web 界面（可选，需要 streamlit）。

安装：
    pip install streamlit

运行：
    streamlit run app.py
"""

import os

import streamlit as st

import ollama_api as oa
from vectorstore import VectorStore

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STORE_DIR = os.path.join(BASE_DIR, "data", "vector_store")
DOCS_DIR = os.path.join(BASE_DIR, "docs")

EMBED_MODEL = os.environ.get("EMBED_MODEL", "bge-m3")

PROMPT_RAG = """根据下面的参考资料回答问题。
若资料中没有依据，请直接回答"资料中未提及"，不要编造。

参考资料：
{context}

问题：{question}
"""


@st.cache_resource
def get_store():
    return VectorStore(STORE_DIR)


st.set_page_config(page_title="本地知识库问答", layout="centered")
st.title("本地私有知识库问答")
st.caption("Ollama + bge-m3 + 自实现向量检索 · 全离线运行，数据不出本机")

store = get_store()

if store.count() == 0:
    st.error("向量库是空的。请先在命令行运行：python ingest.py")
    st.stop()

with st.sidebar:
    st.subheader("知识库")
    for f in sorted(x for x in os.listdir(DOCS_DIR) if x.endswith((".md", ".txt"))):
        st.write(f"· {f}")
    st.metric("入库片段", store.count())
    st.caption(f"向量维度 {store.dim}")

    st.subheader("参数")
    top_k = st.slider("检索片段数 top-k", 1, 6, 3)
    model = st.selectbox("对话模型", ["qwen3:4b", "qwen3.5:4b", "kb-assistant"], index=0)
    show_ctx = st.checkbox("显示检索到的原文", value=True)

question = st.chat_input("输入你的问题，例如：整机保修多久？")

if question:
    with st.chat_message("user"):
        st.write(question)

    with st.spinner("检索中..."):
        hits = store.search(oa.embed(EMBED_MODEL, question), top_k)

    with st.chat_message("assistant"):
        if not hits:
            st.warning("没有检索到相关内容。")
        else:
            context = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
            with st.spinner("生成回答..."):
                answer = oa.chat(
                    model,
                    [{"role": "user", "content": PROMPT_RAG.format(context=context, question=question)}],
                    {"temperature": 0.3, "num_ctx": 4096},
                )
            st.write(answer)
            st.caption("来源：" + "、".join(sorted({h["source"] for h in hits})))

            if show_ctx:
                with st.expander(f"查看检索到的 {len(hits)} 个片段"):
                    for i, h in enumerate(hits, 1):
                        st.markdown(f"**{i}. {h['source']}** · 相似度 {h['score']:.2f}")
                        st.text(h["text"][:400])
                        st.divider()
