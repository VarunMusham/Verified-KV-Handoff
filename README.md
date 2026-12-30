# KVWitness: Verified KV Handoff

Integrity checking for the LLM KV cache, from computation through format conversion and transfer to decoding.
Work in progress for the 2027 OCP Future Technologies Symposium.

## Layout
| Path | Contents |
|---|---|
| `src/kvwitness/` | Library: MX formats, arithmetic tags, seal and unseal |
| `tests/` | Unit tests |
| `experiments/gate/` | First experiment: does the tag catch harmful faults? Kept as it was run |
| `experiments/overhead/` | Speed cost of each step, and a vLLM prefill baseline |
| `experiments/coverage/` | Which stage catches which fault, and false alarms on clean inputs |
| `experiments/spread/` | Projection faults that spread through later layers, with no-fault controls |
| `experiments/baselines/` | Cost of running the projection twice |
| `experiments/demo/` | Prefill and decode in two processes, with recovery |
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
scripts/droplet/push.sh root@<ip>
ssh root@<ip> '. /root/kvwitness/scripts/droplet/env.sh && python experiments/overhead/overhead.py'
scripts/droplet/pull.sh root@<ip>
```

All faults are injected in software. Nothing here measures how often real hardware fails.

## License
Apache 2.0, see [LICENSE](LICENSE).
