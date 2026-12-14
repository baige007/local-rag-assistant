"""阶段 6：性能实测 —— 产出可写进简历的量化指标。

测的字段全部来自 Ollama 原生返回（load_duration / prompt_eval_duration /
eval_duration / eval_count），不是估算值。

用法：
    python bench.py
    python bench.py --models qwen3:4b
"""

import argparse
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")

import ollama_api as oa

PROMPT = "请用大约 150 字介绍什么是检索增强生成（RAG），说明它解决了什么问题。"
DEFAULT_MODELS = ["qwen3:4b", "qwen3.5:4b"]


def bench_once(model, prompt=PROMPT, num_ctx=4096):
    messages = [{"role": "user", "content": prompt}]
    opts = {"temperature": 0.3, "num_ctx": num_ctx}

    t0 = time.perf_counter()
    ttft = None
    final = None
    chars = 0

    for obj in oa.chat_stream(model, messages, opts):
        msg = obj.get("message") or {}
        if ttft is None and (msg.get("content") or msg.get("thinking")):
            ttft = (time.perf_counter() - t0) * 1000
        if msg.get("content"):
            chars += len(msg["content"])
        if obj.get("done"):
            final = obj

    if not final:
        return None

    eval_ns = final.get("eval_duration") or 0
    eval_cnt = final.get("eval_count") or 0
    return {
        "model": model,
        "load_ms": (final.get("load_duration") or 0) / 1e6,
        "prefill_ms": (final.get("prompt_eval_duration") or 0) / 1e6,
        "ttft_ms": ttft or 0,
        "tps": eval_cnt / (eval_ns / 1e9) if eval_ns else 0,
        "out_tokens": eval_cnt,
        "chars": chars,
        "wall_s": time.perf_counter() - t0,
    }


def main():
    ap = argparse.ArgumentParser(description="Ollama 性能实测")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    args = ap.parse_args()

    if not oa.is_up():
        print("连不上 Ollama（127.0.0.1:11434）。请先双击桌面「Ollama 启动.cmd」。")
        return

    local = {m.get("name") or m.get("model") for m in oa.tags()}
    print("=" * 62)
    print("Ollama 性能实测   提示词约 %d 字，num_ctx=4096" % len(PROMPT))
    print("=" * 62)
    print("首次调用含模型加载，数字会比后续大，属正常现象。\n")

    results = []
    oa.unload_all()
    for model in args.models:
        if model not in local:
            print(f"跳过 {model}（未下载，先 ollama pull {model}）")
            continue
        print(f"测试中: {model} ...", end="", flush=True)
        try:
            r = bench_once(model)
        except Exception as e:
            print(f"\r测试中: {model} ... 失败: {e}")
            oa.unload(model)
            continue
        if not r:
            print(f"\r测试中: {model} ... 无返回")
            oa.unload(model)
            continue
        results.append(r)
        print(f"\r测试中: {model} ... 完成 ({r['wall_s']:.1f}s)")
        # 关键：测完立刻卸载，否则下一个模型加载时显存叠加会 OOM
        oa.unload(model)

    if not results:
        print("\n没有可用的实测结果。")
        return

    print("\n" + "-" * 62)
    print(f"{'模型':<16}{'加载(ms)':>10}{'预填充(ms)':>12}{'TTFT(ms)':>11}{'生成(tok/s)':>13}")
    print("-" * 62)
    for r in results:
        print(
            f"{r['model']:<16}{r['load_ms']:>10.0f}{r['prefill_ms']:>12.0f}"
            f"{r['ttft_ms']:>11.0f}{r['tps']:>13.1f}"
        )
    print("-" * 62)

    if len(results) >= 2:
        fast = max(results, key=lambda x: x["tps"])
        slow = min(results, key=lambda x: x["tps"])
        if slow["tps"] > 0:
            print(
                f"\n结论: {fast['model']} 比 {slow['model']} 快 "
                f"{fast['tps'] / slow['tps']:.2f} 倍（{fast['tps']:.1f} vs {slow['tps']:.1f} tok/s）"
            )

    rows = oa.running()
    if rows:
        print("\n当前加载状态（显存分布）:")
        for m in rows:
            size = (m.get("size") or 0) / 1e9
            vram = (m.get("size_vram") or 0) / 1e9
            pct = vram / size * 100 if size else 0
            print(f"  {(m.get('name') or m.get('model')):<16} 总 {size:.2f}GB | 显存 {vram:.2f}GB ({pct:.0f}%)")
        print("\n提示: 显存占比 100% 表示完全驻留显卡；低于 100% 说明溢出到内存，速度会明显下降。")

    print("\n把上面的数字抄进简历数据表（执行计划 11.1 节）。")


if __name__ == "__main__":
    main()
