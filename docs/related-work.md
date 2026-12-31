# Related work

Status: **S** = search summary only, **P** = partly read, **F** = read in full. Nothing marked S or P may support a
claim in the paper until it has been read.

| Work | What it does | How we differ | Status |
|---|---|---|---|
| vLLM PR 72296 (merged 2026-12-10) | Layout-independent checksum of transferred KV blocks | Starts after computation; no format conversion | P |
| SGLang PRs 39500, 46423 (merged) | Adler-32 for KV transfers; mismatched layouts, including dtype, are logged and skipped | We verify across the conversion | P |
| CSNB, arXiv 2610.18557 (SoCC '26) | Norm-bound checks on linear layers against V-ABFT, on Qwen2.5-7B, Mistral-7B, Falcon3-7B and Llama3-8B; checksum verification cost 6 to 13%, norm bound under 5% | Section 5 says that corrupted keys or values already in the KV cache are reused and that neither method detects them. This is the gap KVWitness addresses, a longer version should cite it for that | F |
| Shared prefix bit flips, arXiv 2604.17249 | Bit sensitivity of cached prefix blocks (BF16, values only); SHA-256 over each finished block, checked on every cache hit, recompute on a mismatch | Digest starts from the stored bytes, so a block computed wrongly is sealed as correct. No format conversion. Single-bit faults only | F |
| FT-Transformer, arXiv 2504.02211 | Checksums inside a fused attention kernel and on linear modules, A100; 13.9% average overhead, detection 4.7% on four small models. One checksum is carried through several operations | Checksums of K and V are made when they are loaded, so a wrong cached value is taken as correct. Assumes ECC handles memory and FT-MPI handles interconnect faults; no handoff or format conversion | F |
| AEGIS (OSDI '26) | Online checks for training in production: 35 million GPU hours, 18 confirmed incidents on 13 GPUs, 0.86% overhead with sampling. Only 3 incidents caused a visible failure. All came back on the same GPU, but rarely (about 2 in 10^9 runs in one case). Causes were computation and memory; no communication fault was seen | Training only; no KV cache, handoff or conversion. **Supports us:** the faults seen in the field are the ones a transfer checksum cannot see. **Weighs against us:** its team found no incident with checksums over BF16 outputs, only with sums kept in FP32 inside the kernel. Our tag reads stored BF16 values, so it misses small errors that an in-kernel check would see. The paper says so | F |
| Error propagation, arXiv 2606.02430 (ICS '26) | Fault study of three models on 13 tasks. Single-bit memory faults in the KV cache cost 0.23 to 0.78 accuracy points on ARC; BF16 recovers worse than float16; proposes checksums on selected layers and generating the first token twice | Fault study with partial protection inside one server; no handoff or conversion. **Weighs against us:** single random bit flips in the cache are mostly harmless, so rates must be given for harmful faults only, as the paper does | P (KV cache, formats and mitigation sections) |
| MX resilience, arXiv 2612.32523 | Bit flips in the weights of 21 models in six MX formats; MXFP6 and MXINT8 are the most robust, MXFP8 the least robust MX format | Weights, not the KV cache, and no protection scheme | P (method, results on formats, discussion) |
| GPU error patterns, arXiv 2605.04213 | Gate-level stuck-at (permanent) faults on a production-class GPU: 50.7% of corrupted values are zero, 1.0% NaN or INF, single-bit flips under 40% of bit-flip corruptions, periodic addresses within a warp of 32 | Source of the structured fault shapes. Its faults are permanent, while the injected faults here strike once. A permanent fault can also defeat running a projection twice on the same device | F |
| KV provenance, arXiv 2609.38706 | Binds adapter, sharing domain, precision, weight version and KV representation into the cache key, so incompatible state is never reused; no measurable latency cost | States that its collisions serve correctly computed state under the wrong label. Prevents mixing formats instead of verifying a conversion. Complementary: the identity field of our record can carry its digest | F |
| VeriAttn, arXiv 2606.16352 | A trusted processor verifies GPU attention with random projections, including a running check value g = Vw over cached V entries; limits are twice the largest clean residual. Can run under a disaggregated scheduler as the attention step of each worker | Checks how attention uses the cache, not how the entries were made: projections are left to earlier Freivalds-based schemes. The handoff itself and format conversion are not covered. Must be cited as prior use of a linear check over KV state | F |
| V-ABFT, arXiv 2602.08043 | Tight rounding limits for checksums on one matrix multiplication, 11.98% average overhead on Ascend 910B; checking inside the kernel, before rounding, is about 1000x more sensitive | Covers one multiplication, not the stored entry. In-kernel checking could sharpen the BF16 check | F |
| Fireworks, "Privacy by design" (blog, 2026-12-22) | A tag stamped on each KV entry when it is written, carried through offload and transfer, checked on the GPU before attention reads it; optional payload checksum | Binds identity and position. As far as the post shows, it does not check the arithmetic or a format conversion. Closest record that follows an entry to its use, so the paper cites it | P |
| vLLM PR 71711 (draft) | Sampled check that KV is unchanged after the forward pass wrote it | Starts at the stored entry | S |
| Carry-Through Checksum, arXiv 2609.16742 (IEEE ATS 2026) | Carries one checksum through the layers of a CNN and checks it once at the output, on one Jetson GPU | Closest in spirit: a check that travels with the data. No second server, no KV cache, no position encoding or format conversion. Cited in the paper | P |
| Slalom, arXiv 1806.03287 (ICLR 2019) | Freivalds checks with a precomputed vector, for linear layers on an untrusted GPU | Verifies a computation where it runs, not a stored entry later. Same linear check as the tag, so the paper cites it for that | P |
| SProbe, arXiv 2609.19743; ReaLM, arXiv 2503.24053 | Freivalds checks for quantised GPU arithmetic; statistical ABFT for LLM inference | As above | S |

**Position after this reading:** checksums on projections are established and must not be claimed as new. The open space is
one check that follows a KV entry through position encoding, format conversion and handoff.

**Read in the vLLM and SGLang changes (descriptions and parts of the code):**
- vLLM PR 72296: additive 64-bit sums, started by the scheduler *after prefill finishes* and compared on the decoder. Works across tensor-parallel sizes, block sizes and layouts. On a mismatch it can fail or recompute, so **recovery by recomputing is not new** either.
- SGLang PR 39500: Adler-32, off by default, aborts the request on a mismatch.
- SGLang PR 46423: when the two sides differ in number format or layout, it logs a warning and accepts the data *unverified*.
- Neither checks how the entries were computed, or a format conversion. Our digest does the same job as theirs and could be replaced by it.

**Simple checks in the evaluation:** the range check uses the largest value seen on clean data, plus 10%. A norm bound can never sit
below the largest clean value, so the range check is a fair stand-in for norm-bound checks such as CSNB. CSNB itself was not run.

**What the reading changed in the paper:** the introduction cites AEGIS for where faults occur in the field, and Fireworks and VeriAttn as the
closest work on each side of the gap. The limits section says that in-kernel checks see smaller errors. CSNB and the study of shared
prefix blocks are no longer cited, for space. Both stay relevant for a longer version.
