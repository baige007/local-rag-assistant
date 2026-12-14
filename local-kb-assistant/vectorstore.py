"""轻量本地向量库（纯 Python 实现余弦相似度，无第三方依赖）。

设计取舍：
    - 不引第三方向量数据库，也不依赖 numpy：向量存 JSON，用 math 算余弦相似度。
    - 优点：零安装、零依赖，检索过程每一行都能讲清楚；个人知识库（几千条内）完全够用。
    - 缺点：十万级以上向量检索不如专业库（hnsw 索引）；到那个量级再换 ChromaDB / FAISS。

    要换成 ChromaDB，只需重写 add() 与 search() 两个方法，上层脚本不用动。
"""

import json
import math
import os


class VectorStore:
    def __init__(self, root):
        self.root = root
        self.path = os.path.join(root, "store.json")
        self.docs = []
        self.vectors = []
        self._norms = []
        self.load()

    def load(self):
        if not os.path.exists(self.path):
            return self
        with open(self.path, encoding="utf-8") as f:
            data = json.load(f)
        self.docs = data.get("docs", [])
        self.vectors = data.get("vectors", [])
        self._recompute_norms()
        return self

    def save(self):
        os.makedirs(self.root, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump({"docs": self.docs, "vectors": self.vectors}, f, ensure_ascii=False)

    def reset(self):
        self.docs = []
        self.vectors = []
        self._norms = []
        if os.path.exists(self.path):
            os.remove(self.path)

    def _recompute_norms(self):
        self._norms = [math.sqrt(sum(x * x for x in v)) or 1e-9 for v in self.vectors]

    def add(self, source, text, vector):
        self.docs.append({"source": source, "text": text})
        self.vectors.append(list(vector))
        self._norms.append(math.sqrt(sum(x * x for x in vector)) or 1e-9)

    def count(self):
        return len(self.docs)

    @property
    def dim(self):
        return len(self.vectors[0]) if self.vectors else 0

    def search(self, vector, top_k=3):
        """返回按余弦相似度降序的 top_k 片段。"""
        if not self.vectors:
            return []
        qn = math.sqrt(sum(x * x for x in vector)) or 1e-9
        scored = []
        for i, vec in enumerate(self.vectors):
            dot = 0.0
            for a, b in zip(vec, vector):
                dot += a * b
            scored.append((dot / (self._norms[i] * qn), i))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {
                "source": self.docs[i]["source"],
                "text": self.docs[i]["text"],
                "score": sim,
            }
            for sim, i in scored[:top_k]
        ]
