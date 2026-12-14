"""阶段 4：RAG 问答（命令行入口）。

用法：
    python ask.py
    set CHAT_MODEL=qwen3:4b && python ask.py
"""

import os
import sys

sys.stdout.reconfigure(encoding="utf-8")

import ollama_api as oa
from vectorstore import VectorStore

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STORE_DIR = os.path.join(BASE_DIR, "data", "vector_store")

EMBED_MODEL = os.environ.get("EMBED_MODEL", "bge-m3")
TOP_K = 3

MODEL = os.environ.get("CHAT_MODEL", "kb-assistant")
FALLBACK = "qwen3:4b"

PROMPT_TEMPLATE = """根据下面的参考资料回答问题。
若资料中没有依据，请直接回答"资料中未提及"，不要编造。

参考资料：
{context}

问题：{question}
"""


def main():
    if not oa.is_up():
        print("连不上 Ollama（127.0.0.1:11434）。请先双击桌面「Ollama 启动.cmd」。")
        return

    store = VectorStore(STORE_DIR)
    if store.count() == 0:
        print("向量库是空的，请先运行 python ingest.py")
        return

    print(f"知识库: {store.count()} 个片段 | 对话模型: {MODEL} | top-{TOP_K}")
    print("输入 q 退出\n")

    model = MODEL
    while True:
        try:
            question = input("你的问题: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question or question.lower() == "q":
            break

        hits = store.search(oa.embed(EMBED_MODEL, question), TOP_K)
        if not hits:
            print("没有检索到相关内容\n")
            continue

        print("\n[检索] 命中片段:")
        for i, h in enumerate(hits, 1):
            print(f"  {i}. {h['source']}  (相似度 {h['score']:.2f})")

        context = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
        prompt = PROMPT_TEMPLATE.format(context=context, question=question)

        print("\n[生成中...]")
        messages = [{"role": "user", "content": prompt}]
        opts = {"temperature": 0.3, "num_ctx": 4096}
        try:
            answer = oa.chat(model, messages, opts)
        except Exception:
            if model != FALLBACK:
                print(f"  ({model} 不可用，降级到 {FALLBACK})")
                model = FALLBACK
                try:
                    answer = oa.chat(model, messages, opts)
                except Exception as e:
                    print(f"  调用失败: {e}")
                    continue
            else:
                print("  调用失败，确认 Ollama 在运行")
                continue

        print(f"\n回答: {answer}\n")
        print("-" * 60)


if __name__ == "__main__":
    main()
