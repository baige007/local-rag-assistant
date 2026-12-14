"""阶段 7：RAG 效果评测 —— 用数据证明检索增强真的有用。

做两组对照：
    无 RAG：直接把问题丢给模型（它不知道你的文档）
    有 RAG：先检索 top-k 片段，再让模型基于片段回答

统计"答案命中了标准答案关键词"的比例。命中率是真实测出来的，不要改。

用法：
    python eval.py
    python eval.py --limit 10          # 只跑前 10 题，先试水
    python eval.py --model qwen3.5:4b
"""

import argparse
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")

import ollama_api as oa
from vectorstore import VectorStore

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STORE_DIR = os.path.join(BASE_DIR, "data", "vector_store")

EMBED_MODEL = os.environ.get("EMBED_MODEL", "bge-m3")
TOP_K = 3

# 基于 docs/ 下三份示例文档设计，换文档后请同步换题
QA = [
    ("TC-200 的测温范围是多少？", ["-10", "60"]),
    ("测温精度是多少？", ["0.5"]),
    ("设备使用什么通信协议？", ["Modbus"]),
    ("安装高度有什么要求？", ["1.2", "1.5"]),
    ("整机保修期多久？", ["12"]),
    ("主要部件保修期多久？", ["24"]),
    ("单台网关最多支持多少个节点？", ["64"]),
    ("自动备份在什么时间执行？", ["周日"]),
    ("备份文件保留多少天？", ["30"]),
    ("E01 故障代表什么问题？", ["传感器"]),
    ("E02 故障代表什么问题？", ["通信"]),
    ("OTA 升级对电量有什么要求？", ["30"]),
    ("设备支持 Apple HomeKit 吗？", ["不支持"]),
    ("待机功耗是多少？", ["0.8"]),
    ("设备的防护等级是多少？", ["IP20"]),
    ("无理由退货是多少天？", ["7"]),
    ("屏幕尺寸多大？", ["2.4"]),
    ("设备供电电压是多少？", ["12V"]),
    ("客服电话是多少？", ["400"]),
    ("总线末端电阻正常应为多少欧姆？", ["60"]),
]

PROMPT_RAG = """根据下面的参考资料回答问题。
若资料中没有依据，请直接回答"资料中未提及"，不要编造。

参考资料：
{context}

问题：{question}
"""

SYSTEM_PLAIN = "你是一个设备厂商的客服助手，请简明回答用户问题。"


def ask(model, prompt, system=None):
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    # think=False：评测要求答案本身命中关键词，思考链会吃掉 token 预算
    return oa.chat(model, messages, {"temperature": 0.0, "num_ctx": 4096, "num_predict": 192}, think=False)


def ask_safe(model, prompt, system=None, retries=2):
    """长跑评测时连接可能被重置（WinError 10054），重试而不是整轮崩溃。"""
    for attempt in range(retries + 1):
        try:
            return ask(model, prompt, system)
        except Exception:
            if attempt == retries:
                return ""
            time.sleep(1.5)
    return ""


def norm(s):
    for a, b in [("−", "-"), ("–", "-"), ("—", "-"), ("　", "")]:
        s = s.replace(a, b)
    return s.replace(" ", "").replace("\n", "").replace("\r", "")


def is_hit(answer, keys):
    a = norm(answer)
    return all(norm(k) in a for k in keys)


def main():
    ap = argparse.ArgumentParser(description="RAG 效果评测")
    ap.add_argument("--model", default="qwen3:4b")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 题")
    args = ap.parse_args()

    if not oa.is_up():
        print("连不上 Ollama（127.0.0.1:11434）。请先双击桌面「Ollama 启动.cmd」。")
        return

    store = VectorStore(STORE_DIR)
    if store.count() == 0:
        print("向量库是空的，请先运行 python ingest.py")
        return

    items = QA[: args.limit] if args.limit else QA
    total = len(items)
    print("=" * 60)
    print(f"评测集 {total} 题 | 模型 {args.model} | top-{TOP_K}")
    print("=" * 60)

    plain_ok = rag_ok = 0
    misses = []

    for i, (q, keys) in enumerate(items, 1):
        print(f"\r进度 {i}/{total}  (无RAG {plain_ok} | 有RAG {rag_ok})", end="", flush=True)

        a1 = ask_safe(args.model, q, system=SYSTEM_PLAIN)
        plain_ok += is_hit(a1, keys)

        hits = store.search(oa.embed(EMBED_MODEL, q), TOP_K)
        context = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
        a2 = ask_safe(args.model, PROMPT_RAG.format(context=context, question=q))
        ok = is_hit(a2, keys)
        rag_ok += ok
        if not ok:
            misses.append((q, a2))

    print("\n")
    print("-" * 60)
    print(f"{'无 RAG 命中率':<16}{plain_ok}/{total}  ({plain_ok / total * 100:.1f}%)")
    print(f"{'有 RAG 命中率':<16}{rag_ok}/{total}  ({rag_ok / total * 100:.1f}%)")
    print(f"{'提升':<16}{(rag_ok - plain_ok) / total * 100:+.1f} 个百分点")
    print("-" * 60)

    if misses:
        print("\n有 RAG 但未命中的题（用于调优切分或 top-k）:")
        for q, a2 in misses[:5]:
            print(f"  · {q}")
            print(f"    模型回答: {a2[:80]}...")

    print("\n把命中率抄进简历数据表（执行计划 11.1 节），用实测值，不要修改。")


if __name__ == "__main__":
    main()
