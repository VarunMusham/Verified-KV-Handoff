# Related work

The 13 sources of the paper, and how KVWitness relates to each. Checksums on matrix products and on transfers are established. What was not found
is a check that lets the receiver compare a KV entry with its arithmetic after a change of number format.

## Faults in the field
| Source | What it shows | Relation |
|---|---|---|
| K. Lei et al., Safeguarding LLM Training at Scale, USENIX OSDI 2026 | Online checks over 35 million GPU hours of training: 18 incidents of silent data corruption identified, none from communication | The incidents of this study lay where a transfer checksum cannot see them. It covers training, not KV caches |
| C.-H. Tung et al., The Anatomy of Silent Data Corruption, IEEE/IFIP DSN 2026 | Gate-level study of a GPU: half of the corrupted values are zero, and errors form regular patterns | Source of some of the injected fault shapes |
| N. George et al., Silent Data Corruption in AI, OCP white paper 1.1, 2025 | OCP's view of the problem | Place where an open record could be standardised |

## Checks of the arithmetic
| Source | What it does | Relation |
|---|---|---|
| K.-H. Huang and J. A. Abraham, Algorithm-Based Fault Tolerance for Matrix Operations, IEEE Trans. Comput. C-33(6), 1984 | Checksums for matrix products | Origin of the idea behind the tag |
| H. Dai et al., FT-Transformer, arXiv:2504.02211 | Checksums in attention and linear modules | Protects the computation, and takes a loaded cache value as correct |
| Y. Gao et al., V-ABFT, arXiv:2602.08043 | Tight rounding limits for the checksum of one product | Checks inside the kernel see smaller errors than a check of stored BF16 values |
| F. Tramer and D. Boneh, Slalom, ICLR 2019 | Verifies linear layers that ran on an untrusted processor | Same linear check, used where the layer ran and not on a stored entry later |
| Z. Chen et al., Communication-Efficient Verifiable Attention, arXiv:2606.16352 | Verifies how attention uses the cache | Leaves the projections that make the entries to earlier schemes |
| K. Nazarevych et al., Carry-Through Checksum, IEEE ATS 2026 | Carries one checksum through a convolutional network | Closest in spirit, on one device and without position encoding, KV cache or change of format |

## Checks of the stored or transferred cache
| Source | What it does | Relation |
|---|---|---|
| vLLM, PR 72296 | Additive checksum over KV blocks, for any connector | Starts with the finished cache. The digest of KVWitness follows its construction |
| SGLang, PRs 39500 and 46423 | Optional transfer checksums | Skips the test when the two servers use different formats |
| D. Dzhulgakov, Privacy by Design, Fireworks AI, 2026 | Stamps each entry with tokens, position and layer, and tests the stamp before each read | Shows that the right entry is read, not that it was computed correctly |

## Number formats
| Source | Relation |
|---|---|
| OCP Microscaling Formats (MX) Specification 1.0, 2023 | Defines MXINT8, the payload format, and the other MX formats in the library |
