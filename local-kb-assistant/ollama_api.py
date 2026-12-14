"""Ollama HTTP 客户端（只用 Python 标准库，零第三方依赖）。

为什么不用 ollama 官方 Python 包：
    1. 本机 pip 受系统代理影响，安装第三方包会卡死；
    2. 标准库 urllib 足够完成全部调用，还能显式禁用代理，避免环境变量干扰；
    3. 直接对接 HTTP 接口，接口结构一目了然。

Ollama 默认监听 127.0.0.1:11434。
"""

import json
import urllib.request

BASE = "http://127.0.0.1:11434"

# 关键：显式传空的 ProxyHandler，绕开系统/环境变量里的代理，
# 否则 Windows 注册表里的代理设置会让 127.0.0.1 的请求也走代理而失败。
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _request(path, payload=None, timeout=600):
    url = BASE + path
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    with _opener.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def version():
    return _request("/api/version", timeout=10)


def tags():
    return _request("/api/tags", timeout=30).get("models", [])


def running():
    return _request("/api/ps", timeout=30).get("models", [])


def embed(model, text):
    res = _request("/api/embeddings", {"model": model, "prompt": text})
    return res["embedding"]


def chat(model, messages, options=None, think=None):
    """think=False 可关闭 qwen3 系列的思考链。

    注意：思考链同样消耗 num_predict 预算，预算小的时候会出现
    content 为空、只剩 thinking 的情况，评测里必须关掉。
    """
    payload = {"model": model, "messages": messages, "stream": False}
    if options:
        payload["options"] = options
    if think is not None:
        payload["think"] = think
    res = _request("/api/chat", payload)
    msg = res.get("message") or {}
    return (msg.get("content") or msg.get("thinking") or "").strip()


def chat_stream(model, messages, options=None, timeout=600):
    """流式生成，逐条 yield (obj)。用于测 TTFT。"""
    payload = {"model": model, "messages": messages, "stream": True}
    if options:
        payload["options"] = options
    req = urllib.request.Request(
        BASE + "/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with _opener.open(req, timeout=timeout) as r:
        for line in r:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line.decode("utf-8"))


def is_up():
    try:
        version()
        return True
    except Exception:
        return False


def unload(model):
    """立即卸载模型，释放显存。显存只有 3.2GB，切换模型前必须调用，
    否则新旧模型同时驻留会 OOM（实测会导致 llama-server 直接退出）。"""
    try:
        _request("/api/generate", {"model": model, "keep_alive": 0}, timeout=60)
    except Exception:
        pass


def unload_all():
    for m in running():
        unload(m.get("name") or m.get("model"))
