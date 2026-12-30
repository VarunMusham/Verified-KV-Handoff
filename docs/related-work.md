# Related work

Status: **S** = search summary only, **P** = partly read, **F** = read in full. Nothing marked S or P may support a
claim in the paper until it has been read.

| Work | What it does | How we differ | Status |
|---|---|---|---|
| vLLM PR 72296 (merged 2026-12-10) | Layout-independent checksum of transferred KV blocks | Starts after computation; no format conversion | P |
| SGLang PRs 39500, 46423 (merged) | Adler-32 for KV transfers; mismatched layouts, including dtype, are logged and skipped | We verify across the conversion | P |
| CSNB, arXiv 2610.18557 (SoCC '26) | Norm-bound checks on linear layers, NVIDIA L40S | States that errors already in the KV cache are not detected | P |
| Shared prefix bit flips, arXiv 2604.17249 | BF16 bit sensitivity of prefix blocks; checksum at scheduling time | Checksum covers stored bytes only | P |
| FT-Transformer, arXiv 2504.02211 | Checksums inside a fused attention kernel | Protects attention computation, not the cached entry's later life | S |
| AEGIS (OSDI '26) | Mixed-precision checksums for training in production | Training; no KV cache | P |
| Error propagation, arXiv 2606.02430 (ICS '26) | Fault study and selective protection for inference | Fault study; compare in the fallback | S |
| MX resilience, arXiv 2612.32523 | Fault study of six MX formats | Study of formats, not a protection scheme | S |
| GPU error patterns, arXiv 2605.04213 | Gate-level fault patterns on a production-class GPU | Source of our structured fault shapes | P |
| KV provenance, arXiv 2609.38706 | Binds reused KV state to details such as adapter, precision and weight version | May overlap with our record format; to be checked | S |
| VeriAttn, arXiv 2606.16352 | A trusted processor verifies GPU attention for remote serving | Security goal, and it checks attention; overlap to be checked | S |
| V-ABFT, arXiv 2602.08043 | Adaptive thresholds for low-precision checksums | Possible stronger baseline for the BF16 check | S |

**To read first:** KV provenance, VeriAttn, FT-Transformer, V-ABFT and the full SGLang and vLLM changes. These are the likeliest to overlap.
