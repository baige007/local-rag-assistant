"""阶段 3：把 docs/ 下的文档切分、向量化、写入本地向量库。

用法：
    python ingest.py            # 全量重建
    python ingest.py --append   # 追加到现有库
    python ingest.py --check    # 只看库状态
"""

import argparse
import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8")

import ollama_api as oa
from vectorstore import VectorStore

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(BASE_DIR, "docs")
STORE_DIR = os.path.join(BASE_DIR, "data", "vector_store")

EMBED_MODEL = os.environ.get("EMBED_MODEL", "bge-m3")
CHUNK_SIZE = 500
OVERLAP = 50


def split_text(text, size=CHUNK_SIZE, overlap=OVERLAP):
    """先按空行分段，再聚合成不超过 size 的块；超长段落硬切并保留重叠。"""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, buf = [], ""
    for p in paras:
        if len(p) > size:
            if buf:
                chunks.append(buf)
                buf = ""
            step = max(1, size - overlap)
            for i in range(0, len(p), step):
                piece = p[i:i + size]
                if piece.strip():
                    chunks.append(piece)
        elif buf and len(buf) + len(p) + 2 > size:
            chunks.append(buf)
            buf = p
        else:
            buf = f"{buf}\n\n{p}".strip() if buf else p
    if buf:
        chunks.append(buf)
    return chunks


def show_status(store):
    print(f"向量库: {STORE_DIR}")
    print(f"片段数: {store.count()}")
    if store.count() == 0:
        print("提示: 库是空的，先运行 python ingest.py")
        return
    print(f"向量维度: {store.dim}")
    print(f"嵌入模型: {EMBED_MODEL}")
    print(f"来源文件: {', '.join(sorted({d['source'] for d in store.docs}))}")


def main():
    ap = argparse.ArgumentParser(description="文档入库")
    ap.add_argument("--check", action="store_true", help="只查看库状态")
    ap.add_argument("--append", action="store_true", help="追加模式，默认清空重建")
    args = ap.parse_args()

    store = VectorStore(STORE_DIR)
    if args.check:
        show_status(store)
        return

    if not oa.is_up():
        print("连不上 Ollama（127.0.0.1:11434）。请先双击桌面「Ollama 启动.cmd」。")
        return

    if not args.append:
        store.reset()

    files = sorted(f for f in os.listdir(DOCS_DIR) if f.endswith((".md", ".txt")))
    if not files:
        print(f"docs/ 里没有 md 或 txt: {DOCS_DIR}")
        return
    print("读取文档:", ", ".join(files))

    for fn in files:
        with open(os.path.join(DOCS_DIR, fn), encoding="utf-8") as f:
            text = f.read()
        chunks = split_text(text)
        print(f"  {fn}: {len(chunks)} 个片段")
        for ch in chunks:
            store.add(fn, ch, oa.embed(EMBED_MODEL, ch))
            print(f"\r向量化中... {store.count()}", end="", flush=True)

    store.save()
    print(f"\n入库完成: 共 {store.count()} 条，向量维度 {store.dim}")


if __name__ == "__main__":
    main()
