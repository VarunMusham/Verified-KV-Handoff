# Results in detail

Five open models on one AMD Instinct MI300X, MXINT8 payload, prompts of 1,024 tokens unless stated. `python paper/make_numbers.py`
computes every number of the paper from `results/`. The limits of the tag were fixed before the runs that are reported here: 8 in BF16, 12 in MX,
and 2 for the root mean square over all tokens of a head.

**Damaging** means that the fault moves any of the next 24 output distributions by a KL divergence above 0.01, and further than five fault-free reruns of the same prompt do.

## Faults that strike once
One fault in each of 81,000 real prefills, at one of five steps. Share of the 5,349 damaging faults that was caught:

| Faulty step | Damaging | Checksums and simple checks | With digests and comparison | Every step checked | Receiver's tag alone |
|---|---|---|---|---|---|
| K or V projection | 827 | 99.5% | 99.5% | 99.4% | 98.2% |
| Position encoding | 1,036 | 84.9% | 84.9% | 99.6% | 98.7% |
| Stored entry | 721 | 93.9% | 100% | 100% | 99.7% |
| Conversion to MX | 1,073 | 90.5% | 100% | 100% | 98.7% |
| Conversion to BF16 | 1,692 | 95.2% | 100% | 100% | 99.8% |
| **All** | **5,349** | **92.7%** | **97.0%** | **99.8%** | **99.1%** |

| Model | Damaging | Checksums and simple checks | With digests and comparison | Every step checked | Receiver's tag alone |
|---|---|---|---|---|---|
| Qwen2.5-7B | 1,600 | 84.6% | 93.6% | 99.9% | 98.3% |
| Qwen3-8B | 1,124 | 94.0% | 97.2% | 99.4% | 98.6% |
| Mistral-7B | 899 | 96.2% | 98.8% | 100% | 100% |
| Falcon3-7B | 1,232 | 98.9% | 99.6% | 100% | 99.6% |
| Qwen2.5-14B | 494 | 94.7% | 98.2% | 100% | 100% |

- The simple checks are range, norm and number of zeros, at both servers. Their limits are the tightest that raise no alarm on the test prompts themselves, which favours them.
- Digests of the stored entry and the comparison after conversion are taken to miss nothing, because they compare exact values.

## Defects that stay at the sender
The sender makes the same error every time: 6,000 prefills with a stuck bit in the projection or the rotation, or a wrong bit, row or offset in its position table.

| Defect | Damaging | Checksums and simple checks | With digests and comparison | Every step checked | Receiver's tag alone |
|---|---|---|---|---|---|
| K or V projection | 576 | 99.5% | 99.5% | 99.5% | 97.6% |
| Rotation unit | 650 | 89.7% | 89.7% | 99.4% | 99.1% |
| Position table | 1,615 | 10.2% | 100% | 100% | 98.7% |
| **All** | **2,841** | **46.5%** | **97.5%** | **99.8%** | **98.6%** |

## A receiver on other hardware
An Intel Xeon Platinum 8568Y+ with its own position table checked records made on the MI300X, on new prompts and defects. It caught 2,763 of 2,795 damaging
cases (98.9%), decided like the GPU in all 6,000 prefills with a defect, and raised no alarm on clean ones. The digests of the decoded values differed only where the data held NaN or
infinite values, because the bits of a NaN differ between the two processors. The tag refuses such entries, but a specification would have to fix one NaN pattern.

## False alarms
None in 4,030 clean prefills of up to 8,000 tokens, half of them on text that no earlier run had used. The highest scores were 5.4 in BF16 (limit 8), 6.2 in MX (limit 12)
and 1.8 over all tokens of a head (limit 2). The last margin is thin.

## Cost inside vLLM
Single requests of 2,048 tokens in eager mode, prefill and decode server as two processes on one GPU. One server takes the modes in random order, so that drift affects all of them alike.

| Model | Tags for check 4 only, share of prefill | With checks 1 to 3, share of prefill |
|---|---|---|
| Qwen2.5-7B | 1.7% | 3.5% |
| Qwen3-8B | 2.8% | 5.3% |
| Mistral-7B | 1.7% | 4.4% |
| Falcon3-7B | 1.7% | 3.8% |
| Qwen2.5-14B | 1.8% | 3.7% |

- Tags and noise bytes took the sender 1.1 to 2.3 ms, and check 4 took the receiver 0.3 to 0.6 ms. A digest adds 0.3 ms.
- An earlier timing run with all checks gave 3.7 to 6.2%. Short prompts cost more: 8 to 18% at 512 tokens, against 2 to 5% at 8,192, on Qwen2.5-7B and Qwen3-8B.
- Outside vLLM, guarding an entry until its conversion took 1.8 to 3.4 ms with the tag and 2.3 to 4.9 ms with separate checks.
- Tags on every linear layer would cost far more, 93 to 129% of the prefill at 512 tokens.

## Faults inside vLLM, checked by the receiver alone
Qwen2.5-7B and Qwen3-8B, 200 requests for each model and case. The text is 32 generated tokens.

| Case | Refused of 400 | Passed, and the text changed |
|---|---|---|
| No fault | 0 | 0 of 400 |
| One rounding step in one value | 0 | 73 of 400 |
| K or V projection | 294 | 24 of 106 |
| Conversion at the sender | 361 | 6 of 39 |
| Conversion at the receiver | 296 | 25 of 104 |
| Wrong position table at the sender | 352 (the sender's own checks refused 12) | 17 of 48 |

All 1,303 refused requests then gave the text of a run without a fault. Changed text alone is no sign of damage: one harmless rounding step changes it in 18% of requests,
and the MXINT8 payload alone, without any fault, in 189 of 400.

## Weak spots
- **Severe misses.** Above a KL divergence of 1, the tag missed 10 of 2,306 one-time faults and 12 of 1,387 lasting ones. Checks of every step missed none.
- **Zeroed values.** These are the weakest kind for the tag, with 153 of 163 caught (93.9%).
- **Coarser payloads.** With MXFP8 the tag caught 89.7% in an older run on Qwen2.5-7B.
- **Reach.** The K and V products are 2 to 4% of the arithmetic in the linear layers. A fault in them was damaging in 5.1% of trials, against 1.2% in other linear layers. If faults follow the
  arithmetic, 6 to 16% of the damaging ones strike these products. Of 192 damaging faults in other layers, the receiver caught 121, all through overflow or NaN.
- **Same error on both servers.** A wrong input or weight gets a valid tag, and a software error that both servers share stays hidden.
- **Choice of faults.** The kinds of fault and their mix were chosen for these tests. How often each occurs in the field is unknown.

## Corrections made on the way
| Found | Change |
|---|---|
| Tag vectors without random signs missed two blocks of values that had changed places | Each rotated pair now has a fixed random sign |
| Qwen3 normalises keys after the projection, and an error that the norm hides shrank the key and its tag alike | Check 1 also tests the key before the norm. The recorded scores were judged again |
| 10 of 75 clean prompts of 4,000 tokens on Mistral-7B scored 8.0 to 14.9, above the limit of 8, because rounding errors in a rotated pair were underestimated | Both values of a pair now count with the larger rounding step. The limits did not change, and all runs were scored or measured again, also on new text |
| Small errors in every token passed the limit for single tokens | The root mean square over a head must stay below 2. The limit was committed (0d789de) before any score was seen, and tested on new prompts and defects |
| Early comparisons used separate checks that were incomplete | The baseline now covers every step, position table included. It catches slightly more than the tag |
| MXFP8 alone changed the output of Qwen2.5-7B on most clean prompts | The payload is MXINT8, chosen on clean text only |
| In the vLLM build used here (0.32.1.dev0+g5df63a720), the decode server crashed when a refused prompt was computed again | The decode server ran with the older model runner (`VLLM_USE_V2_MODEL_RUNNER=0`) for these tests |

## Where each result comes from
The scripts run on the server after `. /root/kvwitness/scripts/droplet/env.sh`. `$m` stands for a model name.

| Results | Command |
|---|---|
| `chain`, `clean`, `format`, `vllm` | `scripts/droplet/night.sh`; `STEPS="chain clean"` picks some of its steps. Fresh text: `experiments/chain/clean.py --model $m --fresh` |
| `chain_receiver` | `experiments/chain/receiver_simple.py --model $m --rescore results/chain/<model>_mi300x_MXINT8_p1024.json` |
| `repeat`, first run, and `baselines` | `scripts/droplet/repeat.sh > /root/repeat.out`; `experiments/baselines/recompute_cost.py --model $m` |
| `repeat`, second run, and `clean_all_tokens` | `scripts/droplet/lasting.sh`, after or beside `repeat.sh` |
| `repeat_simple` | `experiments/repeat/repeat.py --model $m --seed 1 --skip 40 --simple` |
| `other_hardware` | `experiments/repeat/repeat.py --model $m --seed 2 --skip 80 --other-hardware` |
| `vllm_receiver` | `scripts/droplet/receiver_speed.sh $m 2048` |
| `vllm`, faults with the receiver's check only | `scripts/droplet/receiver_faults.sh` |
