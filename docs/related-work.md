# Related work

Status: **S** = search summary only, **P** = partly read, **F** = read in full. Nothing marked S or P may support a
claim in the paper until it has been read.

| Work | What it does | How we differ | Status |
|---|---|---|---|
| vLLM PR 72296 (merged 2026-12-10) | Layout-independent checksum of transferred KV blocks | Starts after computation; no format conversion | P |
| SGLang PRs 39500, 46423 (merged) | Adler-32 for KV transfers; mismatched layouts, including dtype, are logged and skipped | We verify across the conversion | P |
| CSNB, arXiv 2610.18557 (SoCC '26) | Norm-bound checks on linear layers, NVIDIA L40S | States that errors already in the KV cache are not detected | P |
| Shared prefix bit flips, arXiv 2604.17249 | BF16 bit sensitivity of prefix blocks; checksum at scheduling time | Checksum covers stored bytes only | P |
| FT-Transformer, arXiv 2504.02211 | Checksums inside a fused attention kernel and on linear projections, A100, about 14% average overhead | Assumes ECC handles memory and MPI handles interconnect faults; no KV cache, handoff or format conversion | P |
| AEGIS (OSDI '26) | Mixed-precision checksums for training in production | Training; no KV cache | P |
| Error propagation, arXiv 2606.02430 (ICS '26) | Fault study and selective protection for inference | Fault study; compare in the fallback | S |
| MX resilience, arXiv 2612.32523 | Fault study of six MX formats | Study of formats, not a protection scheme | S |
| GPU error patterns, arXiv 2605.04213 | Gate-level fault patterns on a production-class GPU | Source of our structured fault shapes | P |
| KV provenance, arXiv 2609.38706 | Binds adapter, sharing domain, precision, weight version and KV representation into the cache key, so incompatible state is never reused | Assumes the state was computed correctly, and prevents mixing formats instead of verifying a conversion. Complementary: our record should carry its provenance digest | P |
| VeriAttn, arXiv 2606.16352 | A trusted processor verifies GPU attention with random projections, including a running linear check value over cached V entries | Untrusted-server setting on one node; no handoff or format conversion. Must be cited as prior use of a linear check over KV state | P |
| V-ABFT, arXiv 2602.08043 | Tight rounding limits for checksums on one matrix multiplication; checking inside the kernel, before rounding, is about 1000x more sensitive | Covers one multiplication, not the stored entry. In-kernel checking could sharpen our BF16 check, and we should say so | P |

**Position after this reading:** checksums on projections are established and must not be claimed as new. The open space is
one check that follows a KV entry through position encoding, format conversion and handoff.

**Read in the vLLM and SGLang changes (descriptions and parts of the code):**
- vLLM PR 72296: additive 64-bit sums, started by the scheduler *after prefill finishes* and compared on the decoder. Works across tensor-parallel sizes, block sizes and layouts. On a mismatch it can fail or recompute, so **recovery by recomputing is not new** either.
- SGLang PR 39500: Adler-32, off by default, aborts the request on a mismatch.
- SGLang PR 46423: when the two sides differ in number format or layout, it logs a warning and accepts the data *unverified*.
- Neither checks how the entries were computed, or a format conversion. Our digest does the same job as theirs and could be replaced by it.

**To read next:** everything marked P, from start to finish.
