---
schema: mindie-graded-unit/1
id: unit-a5-capi-ub2l1-l0c2ub-patterns
revision: 1
tier: L1
category: measurement
domain_path: ascendc-patterns
title: A5 C-API UB to L1 and L0C to UB transfers, pitches and MX scale offsets
evidence_strength: reproduced_empirical
conditions:
  soc: [Ascend950DT]
  npu_model: [Ascend950DT_9582]
  cann: [9.3.0.P253]
  torch: [2.13.0+cpu]
  torch_npu: [2.13.0.post1]
  dtype: [bfloat16, float32, fp8_e4m3fn, fp4_e2m1, fp8_e8m0]
  op_family: [matmul, grouped_matmul]
inherits_from: []
provenance:
  source_type: reproduced_empirical
  source_locator: "In-card 1C2V A5 tile experiments, BF16 seeds 1234 and 9876, MX seeds 310, 731 and 1955, 2026-12-16"
  supersedes: []
triggers:
  keywords: [AscendC, dav-3510, UB2L1, L0C2UB, ND2NZ, DN2NZ, FIX, MMAD, MX, UE8M0, stride, 搬运, 步长, 双缓冲]
  error_signatures:
  - The first MX tile matches but the second bank uses the wrong scale
  - A rectangular BF16 tile loses half of an all-ones dot product
---

# Check pitches and scale addresses before changing the pipeline

These measurements used C++20 device-only builds for `dav-3510` and a
single MIX launch with one AIC and two AIVs per block. The product is
`A[M,K] × B[N,K]ᵀ` with FP32 accumulation. Two simultaneous observations
of the result distinguish a data or MMAD error from a destination error.
Use FIX to write FP32 to GM and BF16 to the UB of AIV1. Have AIV1 copy
that tile to a separate output after the FIX completion signal.

## Two in-bounds rejection tests

Both tests reproduced the complete output below on three successive runs.
Initialize every location that the consumer might read, including locations
skipped by the mutated transfer. Prefill output with NaNs and verify guards.

| Input and one changed field | Control | Deliberate mutation |
| --- | --- | --- |
| BF16 ones, M32 N48 K64, L0A destination stride | 2 gives 64 in all 1,536 cells | 4 gives 32 in all 1,536 cells |
| E4M3FN, M16 N16 K64, L0A and L0B data at byte 32,768, scale destination offset | 2,048 gives 1 in all 256 cells | 1,024 gives 4 in all 256 cells |

For BF16, convert A and B to NZ. Clear the L0A region consumed by MMAD
by first loading a zero tile. Keep B's destination stride at 3. Load A
with two groups of 16 rows and four K groups of 32 bytes. The measured
destination strides count groups of rows, `M/16` and `N/16`. Substituting
`K/16` for A's stride leaves zero groups in the consumed region. Reserve
space for all 14 fractals touched or skipped by the mutated A load.

For MX, set only column zero of each operand to one. Use two UE8M0
scale bytes per row, one for each group of 32 values. Initialize both
scale banks at the consumed position to byte 128, then write byte 127
using the test offset. At a data offset of 32,768 bytes, dividing by 16
replaced the scales. Dividing by 32 left both factors of two in place.
A separate 256 × 16 × 64 MX probe also used the second bank. These
observations cover byte offsets 0 and 32,768 for this data format.

## Pitched copies

Use successive 16 × 16 BF16 bands filled with 1, 2, …, 8. Each band is
512 bytes. Use a destination pitch of 512 bytes and a source pitch
measured from one band start to the next.

| Transfer tested | Source pitches in bytes | Measured destination bands |
| --- | --- | --- |
| Seven-argument GM to L1, two bands, initialize three bands to −9 | 1,024 / 1,536 / 2,048 | (1,3,−9) / (1,4,−9) / (1,5,−9) |
| Six-argument GM to UB, three bands | 1,024 | (1,3,5) |

For the first overload, express length and both pitches in 32-byte
blocks. Observe L1 using an identity matrix and a 16 × 48 product.
For the second overload, supply bytes and read UB back to GM. Passing
the gap between adjacent bands would select a different source band.

## End-to-end tile checks

* For M32 N48 K64, draw A then B using a CPU generator with seed 1234
  or 9876 and integer values from −12 through 12. Convert to BF16.
  Check ND2NZ on both inputs, DN2NZ on contiguous Bᵀ, and a third path
  moving 6,144 bytes of preformatted B from AIV0 UB to L1. All six
  products matched a CPU FP64 product cast separately to FP32 and BF16.
* For M32 N48 K256, use CPU seeds 310, 731 and 1955. Draw integer A
  from −6 through 6, then unsigned packed bytes for B. Set the first
  two packed rows to bytes 0 through 255 in order. Draw A then B scale
  bytes from 125 through 129. Decode the low nibble first. Expand signed
  E2M1 values divided by 64 into 12,288 E4M3FN bytes and add six once
  to each B scale byte. Pack scale pairs in row-group, K-group, row,
  pair order with 16 rows and 64 K elements per group. Expanded bytes
  and both outputs matched on all three seeds. For general source scales
  accept 0 through 248, reject 249 through 254 and preserve 255. Adding
  six to an entire packed 16-bit word fails to compensate both bytes.
* The E4M3FN vector probe preserved all 254 finite values including both
  zero signs and classified the two NaN encodings. In the MX to FP32
  probe with unit data, UE8M0 byte 255 produced NaN. Byte 0 paired with
  byte 127 gave zero at a mathematical result of 2⁻¹²⁷. Doubling the
  data produced 2⁻¹²⁶. Pairing bytes 0 and 254 gave one in either order.
  A separate byte 1 times 0.5 also gave zero. The observed underflow
  does not justify replacing every scale byte 0 with a zero multiplier.

## Handoffs in the tested MIX grid

AIV0 published the formatted UB payload from MTE3. The AIC waited on
MTE1 before reading L1. In the reverse direction FIX signaled AIV1,
which waited on MTE3 before copying UB to GM. The AIC used tag
`16 × subblock + local_tag` and each AIV used its local tag. A slot
can be reused only after its last reader signals completion. The forward
signal alone says nothing about when the buffer can be overwritten.

A separate two-slot copy test used a local mutex on MTE2 and MTE3,
ten 1,024-byte transfers per AIV and a final rendezvous including empty
workers. With 1, 4 and 32 co-resident triplets and three repetitions,
all 2,220 payloads and their surrounding guards matched. This test
covers those grid sizes on the specified chip and software stack.
