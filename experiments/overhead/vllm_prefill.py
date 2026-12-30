"""Prefill time in vLLM, as a tuned baseline for the cost of the checks.

Times one request that produces a single token, so it includes vLLM's own scheduling and sampling.
KVWitness is not running inside vLLM here: this only gives a fairer prefill time to compare against.
"""
import argparse, json, statistics, time
from pathlib import Path
import torch, vllm
from vllm import LLM, SamplingParams

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B")
    ap.add_argument("--tokens", type=int, nargs="+", default=[512, 2048, 8192])
    ap.add_argument("--reps", type=int, default=20)
    a = ap.parse_args()
    top = max(a.tokens)
    llm = LLM(a.model, dtype="bfloat16", max_model_len=top + 8, max_num_batched_tokens=top + 8, max_num_seqs=8,
              enable_prefix_caching=False, gpu_memory_utilization=0.5, seed=0)
    vocab = llm.get_tokenizer().vocab_size
    one = SamplingParams(max_tokens=1, temperature=0, ignore_eos=True, detokenize=False)
    commit = ROOT / "COMMIT"
    out = dict(commit=commit.read_text().strip() if commit.exists() else None, model=a.model, hardware=torch.cuda.get_device_name(0),
               vllm=vllm.__version__, torch=torch.__version__, reps=a.reps, prefix_caching=False, runs=[])
    g = torch.Generator().manual_seed(0)
    for T in a.tokens:
        ms = []
        for i in range(a.reps + 5):                                   # the first five are warm-up
            ids = torch.randint(1000, min(vocab, 32000), (T,), generator=g).tolist()
            t = time.perf_counter()
            r = llm.generate([{"prompt_token_ids": ids}], one, use_tqdm=False)
            ms.append((time.perf_counter() - t) * 1e3)
            assert len(r[0].prompt_token_ids) == T and len(r[0].outputs[0].token_ids) == 1
        ms = ms[5:]
        out["runs"].append(dict(tokens=T, median_ms=round(statistics.median(ms), 3), range_ms=[round(min(ms), 3), round(max(ms), 3)]))
        print(json.dumps(out["runs"][-1]), flush=True)
    d = ROOT / "results" / "overhead" / "vllm"; d.mkdir(parents=True, exist_ok=True)
    (d / f"{a.model.split('/')[-1]}_mi300x_b1.json").write_text(json.dumps(out, indent=1) + "\n", newline="\n")


if __name__ == "__main__":
    main()
