# Related work

Status: **S** = search summary only, **P** = partly read, **F** = read in full. Nothing marked S or P may support a
claim in the paper until it has been read.

| Work | What it does | How we differ | Status |
|---|---|---|---|
| vLLM PR 72296 (merged 2026-12-10) | Layout-independent checksum of transferred KV blocks | Starts after computation; no format conversion | P |
| SGLang PRs 39500, 46423 (merged) | Adler-32 for KV transfers; mismatched layouts, including dtype, are logged and skipped | We verify across the conversion | P |
| CSNB, arXiv 2610.18557 (SoCC '26) | Norm-bound checks on linear layers against V-ABFT, on Qwen2.5-7B, Mistral-7B, Falcon3-7B and Llama3-8B; checksum verification cost 6 to 13%, norm bound under 5% | Section 5 says that corrupted keys or values already in the KV cache are reused and that neither method detects them. This is the gap KVWitness addresses, so the paper cites it for that | F |
| Shared prefix bit flips, arXiv 2604.17249 | Bit sensitivity of cached prefix blocks (BF16, values only); SHA-256 over each finished block, checked on every cache hit, recompute on a mismatch | Digest starts from the stored bytes, so a block computed wrongly is sealed as correct. No format conversion. Single-bit faults only | F |
| FT-Transformer, arXiv 2504.02211 | Checksums inside a fused attention kernel and on linear modules, A100; 13.9% average overhead, detection 4.7% on four small models | Assumes ECC handles memory and FT-MPI handles interconnect faults; no KV cache reuse, handoff or format conversion | P (design, fault model and evaluation) |
| AEGIS (OSDI '26) | Mixed-precision checksums for training in production | Training; no KV cache | P |
| Error propagation, arXiv 2606.02430 (ICS '26) | Fault study and selective protection for inference | Fault study; compare in the fallback | S |
| MX resilience, arXiv 2612.32523 | Fault study of six MX formats | Study of formats, not a protection scheme | S |
| GPU error patterns, arXiv 2605.04213 | Gate-level stuck-at (permanent) faults on a production-class GPU: 50.7% of corrupted values are zero, 1.0% NaN or INF, single-bit flips under 40% of bit-flip corruptions, periodic addresses within a warp of 32 | Source of the structured fault shapes. Its faults are permanent, while the injected faults here strike once. A permanent fault can also defeat running a projection twice on the same device | F |
| KV provenance, arXiv 2609.38706 | Binds adapter, sharing domain, precision, weight version and KV representation into the cache key, so incompatible state is never reused | States that its collisions serve correctly computed state under the wrong label. Prevents mixing formats instead of verifying a conversion. Complementary: the identity field of our record can carry its digest | P (contract, threat model, related work) |
| VeriAttn, arXiv 2606.16352 | A trusted processor verifies GPU attention with random projections, including a running check value g = Vw over cached V entries; limits calibrated on clean FP16 runs | Checks how attention uses the cache, not how the entries were made: it leaves projections to earlier Freivalds-based schemes. One node, no handoff or format conversion. Must be cited as prior use of a linear check over KV state | P (design, verification, evaluation) |
| V-ABFT, arXiv 2602.08043 | Tight rounding limits for checksums on one matrix multiplication, 11.98% average overhead on Ascend 910B; checking inside the kernel, before rounding, is about 1000x more sensitive | Covers one multiplication, not the stored entry. In-kernel checking could sharpen the BF16 check | F |

**Position after this reading:** checksums on projections are established and must not be claimed as new. The open space is
one check that follows a KV entry through position encoding, format conversion and handoff.

**Read in the vLLM and SGLang changes (descriptions and parts of the code):**
- vLLM PR 72296: additive 64-bit sums, started by the scheduler *after prefill finishes* and compared on the decoder. Works across tensor-parallel sizes, block sizes and layouts. On a mismatch it can fail or recompute, so **recovery by recomputing is not new** either.
- SGLang PR 39500: Adler-32, off by default, aborts the request on a mismatch.
- SGLang PR 46423: when the two sides differ in number format or layout, it logs a warning and accepts the data *unverified*.
- Neither checks how the entries were computed, or a format conversion. Our digest does the same job as theirs and could be replaced by it.

**Simple checks in the evaluation:** the range check uses the largest value seen on clean data, plus 10%. A norm bound can never sit
below the largest clean value, so the range check is a fair stand-in for norm-bound checks such as CSNB. CSNB itself was not run.

**To read next:** AEGIS, and the remaining sections of the rows marked P.
