# KVWitness: Verified KV Handoff

Integrity checking for the LLM KV cache, from computation through format conversion and transfer to decoding.
Work in progress for the 2027 OCP Future Technologies Symposium.

## Layout
| Path | Contents |
|---|---|
| `src/kvwitness/` | Library: MX formats, arithmetic tags, seal and unseal |
| `tests/` | Unit tests |
| `experiments/chain/` | Main experiment: one fault at any step of a real prefill, judged against fault-free reruns, and scores of clean runs |
| `experiments/vllm/` | KVWitness as a KV connector for vLLM: cost, and faults in a running prefill and decode pair |
| `experiments/format/` | Effect of each MX format on fault-free output, used to choose the payload format |
| `experiments/baselines/` | Cost of running the projection twice |
| `experiments/gate/`, `coverage/`, `spread/`, `overhead/`, `demo/` | Earlier experiments, kept as they were run. The main experiment replaces their results |
| `results/` | Measured results, by experiment, model and hardware |
| `scripts/droplet/` | Set up, push to and pull from an MI300X droplet |
| `paper/` | Two-page paper. `paper/build.sh` fills in every number from `results/` |
| `poster/` | A1 poster, built on OCP's template by `poster/make_poster.py` |
| `submission/` | Answers for the submission form |
| `docs/` | [Direction](docs/direction.md), [results log](docs/results-log.md), [related work](docs/related-work.md), [call for papers](docs/cfp.md) |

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
