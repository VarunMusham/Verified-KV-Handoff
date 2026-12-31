"""One vLLM server of a prefill and decode pair. The two servers are two processes that share a directory in memory.

prefill: sends the cache of every prompt and reports the time per request, one request at a time and then all at once.
decode:  loads the caches and reports the time to the first token, and the text that follows.
Usage: python serve.py prefill|decode --mode none|checksum|kvwitness|layers|cycle --store DIR --out FILE [--fault project|encode|decode|ulp|table] ...
"""
import argparse, json, os, statistics, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ["PYTHONPATH"] = f"{HERE}:{os.environ.get('PYTHONPATH', '')}"; sys.path.insert(0, str(HERE))
ap = argparse.ArgumentParser()
ap.add_argument("role", choices=["prefill", "decode"]); ap.add_argument("--mode", default="kvwitness"); ap.add_argument("--store", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--model", default="Qwen/Qwen2.5-7B"); ap.add_argument("--tokens", type=int, default=2048); ap.add_argument("--requests", type=int, default=40); ap.add_argument("--generate", type=int, default=1)
ap.add_argument("--fault", default=""); ap.add_argument("--memory", type=float, default=0.3); ap.add_argument("--timing", action="store_true"); ap.add_argument("--burst", type=int, default=0)
ap.add_argument("--cache-gb", type=float, default=0, help="a fixed size of the KV memory, for several servers on one GPU"); ap.add_argument("--plain", action="store_true", help="no connector at all")


def main():
    a = ap.parse_args()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig
    tok = AutoTokenizer.from_pretrained(a.model); sets = json.loads((HERE.parents[1] / "data" / "prompts.json").read_text(encoding="utf-8")); texts = [t for group in zip(*sets.values()) for t in group]
    ids = tok("\n\n".join(texts[: 2 * (a.requests + a.burst + 8) * max(1, a.tokens // 1024)])).input_ids; prompts = [ids[i * a.tokens:(i + 1) * a.tokens] for i in range(a.requests + a.burst + 8)]; assert len(prompts[-1]) == a.tokens
    log = a.out + ".steps"; Path(log).unlink(missing_ok=True); extra = dict(mode=a.mode, shared_storage_path=a.store, log=log, fault=a.fault, timing=a.timing, slots=a.requests + a.burst + 9, tokens=a.tokens)
    kv = None if a.plain else KVTransferConfig(kv_connector="KVWitnessConnector", kv_connector_module_path="kvwitness_connector", kv_role="kv_producer" if a.role == "prefill" else "kv_consumer", kv_load_failure_policy="recompute", kv_connector_extra_config=extra)
    llm = LLM(model=a.model, dtype="bfloat16", enforce_eager=True, async_scheduling=False, gpu_memory_utilization=a.memory, kv_cache_memory_bytes=int(a.cache_gb * 2**30) or None, max_model_len=a.tokens + a.generate + 8, max_num_batched_tokens=max(16384, a.tokens + 64), max_num_seqs=16, enable_prefix_caching=False, disable_log_stats=True, kv_transfer_config=kv)
    ask = SamplingParams(max_tokens=a.generate, temperature=0, ignore_eos=True); times, texts = [], []
    for p in prompts[-8:]: llm.generate({"prompt_token_ids": p}, ask, use_tqdm=False)          # warm up, including compilation
    for p in prompts[: a.requests]:
        t = time.perf_counter(); r = llm.generate({"prompt_token_ids": p}, ask, use_tqdm=False)[0]; times.append(1e3 * (time.perf_counter() - t)); texts.append(list(r.outputs[0].token_ids))
    out = {k: v for k, v in vars(a).items()} | dict(median_ms=round(statistics.median(times), 3), ms=[round(t, 3) for t in times], outputs=texts)
    if a.burst:
        t = time.perf_counter(); llm.generate([{"prompt_token_ids": p} for p in prompts[a.requests:a.requests + a.burst]], ask, use_tqdm=False); out["burst_tokens_per_s"] = round(a.burst * a.tokens / (time.perf_counter() - t))
    Path(a.out).write_text(json.dumps(out) + "\n"); print("SERVE_DONE", {k: out[k] for k in ("role", "mode", "tokens", "median_ms")}, out.get("burst_tokens_per_s"))


if __name__ == "__main__": main()
