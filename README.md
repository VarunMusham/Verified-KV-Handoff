# KVWitness: Verified KV Handoff

When LLM inference is split across two servers, the server that reads the KV cache cannot tell whether it was right when it was sent.
KVWitness sends a small record with each cache entry. Its arithmetic tag is made when a key or value is computed and stays valid through
rotary position encoding and conversion to an OCP MX format, so the receiver can test all of these steps with one check of its own.

## Results
Five open models, AMD Instinct MI300X, MXINT8 payload. Damaging faults caught:

| | One-time faults (5,349) | Lasting defects at the sender (2,841) |
|---|---|---|
| Checksums and simple checks | 92.7% | 46.5% |
| The same, with digests and a comparison after conversion | 97.0% | 97.5% |
| Separate checks of every step, on both servers | 99.8% | 99.8% |
| **The tag, checked at the receiver alone** | **99.1%** | **98.6%** |

- No false alarm in 4,030 clean prefills.
- Inside vLLM, making the tags adds 1.7 to 2.8% to a 2,048-token prefill, and the check takes the receiver 0.3 to 0.6 ms.
- The tag covers the K and V products and the steps after them, not the rest of the prefill. The sender is trusted to make the tag from the input of the projection, so this guards against faults, not attackers.

The [results log](docs/results-log.md) has every experiment, including what failed and what was corrected on the way.

## Layout
| Path | Contents |
|---|---|
| `src/kvwitness/` | Library: MX formats, arithmetic tags, seal and unseal |
| `tests/` | Unit tests |
| `experiments/chain/` | Main experiment: one fault at any step of a real prefill, judged against fault-free reruns, and scores of clean runs |
| `experiments/vllm/` | KVWitness as a KV connector for vLLM: cost, and faults in a running prefill and decode pair |
| `experiments/format/` | Effect of each MX format on fault-free output, used to choose the payload format |
| `experiments/repeat/` | Defects that stay at the sender, a CPU as the receiver, and simple checks on the same defects |
| `experiments/baselines/` | Cost of separate checks, and of running the projection twice |
| `experiments/gate/`, `coverage/`, `spread/`, `overhead/`, `demo/` | Earlier experiments, kept as they were run. The main experiment replaces their results |
| `results/` | Measured results, by experiment, model and hardware. `results/pilots/` holds early trials that no result uses |
| `scripts/droplet/` | Set up, push to and pull from an MI300X droplet |
| `paper/` | Two-page paper. `paper/build.sh` fills in every number from `results/` |
| `poster/` | A1 poster, built on OCP's template by `poster/make_poster.py` |
| `submission/` | Answers for the submission form |
| `docs/` | [Direction and claim](docs/direction.md), [results log](docs/results-log.md), [related work](docs/related-work.md), [call for papers](docs/cfp.md) |

## Use
```bash
pip install -e ".[experiments,test]"
pytest
```

On a droplet:
```bash
ssh root@<ip> 'bash -s' -- Qwen/Qwen2.5-7B < scripts/droplet/setup.sh
python data/build_prompts.py && scp data/prompts.json root@<ip>:/root/kvwitness/data/
scripts/droplet/push.sh root@<ip>
ssh root@<ip> '. /root/kvwitness/scripts/droplet/env.sh && bash scripts/droplet/night.sh'
scripts/droplet/pull.sh root@<ip>
```

All faults are injected in software. Nothing here measures how often real hardware fails.

## License
Apache 2.0, see [LICENSE](LICENSE).
