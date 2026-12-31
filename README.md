# KVWitness: Verified KV Handoff

When LLM inference is split across two servers, the server that reads the KV cache cannot tell whether it was right when it was sent.
KVWitness sends a small record with each cache entry. Its arithmetic tag is made when a key or value is computed and stays valid through
rotary position encoding and conversion to an OCP MX format, so the receiver can test all of these steps with one check of its own.

**[Paper (2 pages)](paper/KVWitness-paper.pdf)** | **[Poster](poster/KVWitness-poster.pdf)** | [Results in detail](docs/results.md) | [Related work](docs/related-work.md)

## How it works
A key or value is `y = Wx + b`. For a fixed vector `u`, the tag `uy = (uW)x + ub` is computed from the input `x` alone, so an error in `y` shows as a mismatch.
Rotating `u` like the key keeps the tag valid after position encoding. The mismatch is divided by the rounding noise expected for the
number format, so the same limits serve every model: 8 for one token in BF16, 12 after a conversion to MX, and 2 for the root mean square over all tokens of a head.

| Check | Where | What it compares |
|---|---|---|
| 1 | Sender | The entry in the cache with its tag |
| 2 | Sender | The converted values with the original |
| 3 | Receiver | A digest of the values that it decoded |
| **4** | **Receiver** | **Its own copy with the tag, using its own position table** |

Check 4 spans every step and can be used alone. Checks 1 to 3 add the place of the fault.

## Results
Five open models, AMD Instinct MI300X, MXINT8 payload. Damaging faults caught:

| | One-time faults (5,349) | Lasting defects at the sender (2,841) |
|---|---|---|
| Checksums and simple checks | 92.7% | 46.5% |
| The same, with digests and a comparison after conversion | 97.0% | 97.5% |
| Separate checks of every step, on both servers | 99.8% | 99.8% |
| **The tag, checked at the receiver alone** | **99.1%** | **98.6%** |

- No false alarm in 4,030 clean prefills of up to 8,000 tokens.
- Inside vLLM, making the tags adds 1.7 to 2.8% to a prefill of 2,048 tokens, and check 4 takes the receiver 0.3 to 0.6 ms.
- An Intel Xeon receiver, checking records made on the MI300X, decided like the GPU in all 6,000 prefills with a defect.

## Limits
- The tag covers the K and V products and the steps after them, which is 2 to 4% of the arithmetic in the linear layers.
- The sender is trusted to make the tag from the input of the projection, so KVWitness guards against faults, not attackers.
- All faults were injected in software, on one GPU that ran both servers. Nothing here measures how often real hardware fails.
- Checks of every step catch slightly more. The tag wins by its place and its cost, not by its reach.

## Use
```bash
pip install -e ".[experiments,test]"
pytest
```

`kvwitness.seal` makes the record at the sender and `kvwitness.unseal` checks it at the receiver. [tests/test_handoff.py](tests/test_handoff.py)
shows both, and [kvwitness_connector.py](experiments/vllm/kvwitness_connector.py) is the KV connector for vLLM.

## Reproduce
**The numbers, from the stored results.** This needs only Python. It computes every measured number of the paper and prints it by name:
```bash
python paper/make_numbers.py
```

**The measurements, on an MI300X server.** `<host>` is a login such as `root@` and the address of the server:
```bash
pip install datasets && scripts/fetch_corpus.sh && python data/build_prompts.py
M="Qwen/Qwen2.5-7B Qwen/Qwen3-8B mistralai/Mistral-7B-v0.1 tiiuae/Falcon3-7B-Base Qwen/Qwen2.5-14B"
ssh <host> 'bash -s' -- $M < scripts/droplet/setup.sh
scripts/droplet/push.sh <host> && scp data/prompts.json <host>:/root/kvwitness/data/
ssh <host> '. /root/kvwitness/scripts/droplet/env.sh && bash scripts/droplet/night.sh'
scripts/droplet/pull.sh <host>
```
`night.sh` runs the main experiment, the clean runs, the choice of format, and cost and faults inside vLLM. The other runs, and the
result folder of each, are listed in [docs/results.md](docs/results.md#where-each-result-comes-from).

## Layout
| Path | Contents |
|---|---|
| `src/kvwitness/` | Library: MX formats, tags, seal and unseal |
| `tests/` | Unit tests |
| `experiments/` | `chain` (main experiment), `repeat` (lasting defects), `vllm` (connector, cost and faults), `baselines` (cost of separate checks), `format` (choice of payload format), and `faults.py` (the injected faults) |
| `results/` | Measured results by experiment and model. Except for the vLLM runs, each file names the commit that made it |
| `scripts/` | Set-up and run scripts for the GPU server |
| `paper/`, `poster/` | The finished PDFs, and `make_numbers.py` |
| `docs/` | Results in detail, and related work |

## License
Apache 2.0, see [LICENSE](LICENSE).
