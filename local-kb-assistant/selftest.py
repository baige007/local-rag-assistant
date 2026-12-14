"""自测脚本：不依赖嵌入模型，验证服务连通、向量库逻辑、切分边界。

用法：
    python selftest.py
"""

import os
import random
import shutil
import sys
import tempfile

sys.stdout.reconfigure(encoding="utf-8")

import ollama_api as oa
from vectorstore import VectorStore

print("=== 1. Ollama 服务连通 ===")
print("is_up:", oa.is_up(), "| version:", oa.version())

print("\n=== 2. 向量库核心逻辑 ===")
tmp = os.path.join(tempfile.gettempdir(), "_vs_test")
shutil.rmtree(tmp, ignore_errors=True)
store = VectorStore(tmp)
random.seed(42)
texts = ["保修期十二个月", "测温精度零点五度", "支持Modbus协议", "防护等级IP20", "备份保留三十天"]
for i, t in enumerate(texts):
    store.add(f"doc{i}.md", t, [random.random() for _ in range(16)])
print("入库:", store.count(), "条, 维度:", store.dim)

vec = store.vectors[2][:]
hits = store.search(vec, 2)
print("用第3条自身向量检索, top-2:")
for h in hits:
    print(f"   {h['source']} 相似度={h['score']:.4f}  {h['text']}")
assert hits[0]["source"] == "doc2.md", "自身检索应排第一"
assert abs(hits[0]["score"] - 1.0) < 1e-6, "自身相似度应为 1"

store.save()
store2 = VectorStore(tmp)
print("重新加载:", store2.count(), "条, 维度:", store2.dim)
assert store2.count() == 5 and store2.dim == 16

hits2 = store2.search(vec, 1)
print("重载后检索:", hits2[0]["source"], f"{hits2[0]['score']:.4f}")
shutil.rmtree(tmp, ignore_errors=True)

print("\n=== 3. 切分逻辑 ===")
from ingest import split_text

sample = "短段落一。\n\n" + "长" * 1200 + "\n\n短段落二。"
chunks = split_text(sample, 500, 50)
print("原文长度:", len(sample), "-> 切成", len(chunks), "块")
print("各块长度:", [len(c) for c in chunks])
assert all(len(c) <= 500 for c in chunks), "任何一块都不应超过 500 字"
assert len(chunks) >= 3

print("\n全部断言通过，核心逻辑正确。")
