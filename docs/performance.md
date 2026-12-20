<!--
SPDX-FileCopyrightText: 2026 Ivan K
SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
See the repository LICENSING.md for mathematical and third-party material.
-->

# Performance

Historical benchmark (before the current stage tables and reference capture): one server with 2 GPUs of sm_89 with 48 GB each, CUDA 12.4. Model: Qwen4-35B-A3B bf16. Sample set: about 1.0 M tokens
(1011 sequences of 1024: the vocabulary once and 768 chunks of the text, `--ol-par 8`), q4_K. Times are of a whole run
(`optiq-layer`, layers one after the other); the stages are those of layer 4, an ordinary layer.

| what | time |
|---|---|
| layer 4, stage 1 (attention), capture + search | 15.1 + 17.2 s |
| stage 2 | 5.3 + 0.8 s |
| stage 3 | 6.3 + 11.8 s |
| stage 4 | 7.6 + 7.6 s |
| stage 5 | 8.7 + 17.2 s |
| stage 6 | 6.6 + 0.8 s |
| stage 7, gate and up of all experts | 24.0 + 26.7 s ($`\kappa_2`$ 3.0042e-4 / 2.8737e-4) |
| stage 8, down experts + shared expert, 2 sweeps, 2 GPUs | 13.1 + 39.3 s ($`\kappa_2`$ 6.7478e-7 / 6.2036e-7 after the sweeps) |
| capture, 8 stages of one layer | about 87 s |
| layer 4, all 8 stages and the carried stream, 2 GPUs | 237.9 s |
| layer 0 | 218.2 s |
| layer 1 (the PLE layer: the only one with `ple_key` and `ple_value`, its 20 GB table is read through the page cache) | 845.9 s |
| layers 22, 32, 33, 35 (heavy: a tensor that takes long to heal, see the first note at the top) | 780-1136 s |

The other layers take 166-370 s, layer 6 403 s.

> [!NOTE]
> The numbers are approximate and may differ on other models and other hardware; I hope they will be faster, since I keep
> optimising, and I do not always update this table. They are here as examples, so that it does not look like pretty mathematics
> that barely works for a week.

What the speed rests on:

1. The error of the output group stays on the device for the whole stage; members are swapped in and out there, and row
   copies are one masked kernel. Device memory comes from a pool and every worker has its own stream.
2. The capture builds the PLE embedding gather (a 20 GB table) only when the PLE layer is inside `QS_START..QS_STOP`.
3. Four workers per device keep the CPU (starting points) and the GPU (descent) busy together.
4. The weights and their plain quantization depend on nothing the capture produces, so a background thread prepares
   them for the next layer while this one runs.
5. The register kernel, 32-bit indices, `float4` loads and the maintained vectors $`w_d, w_m, w_q`$ and $`z`$ (see
   [Engine implementation](engine.md)).

Where the time goes: in stage 7 about three quarters of the descent time is the update of $`g`$ by rows of $`G`$, and the
wall time is bound by the CPU side, the two starting quantizations per slice. Several sequences per decode (`--ol-par`)
give the same $`\kappa_2`$ and the same time as one.

Quantization types on the same dump (stage 4, `ssm_out`, 2048 rows): mean $`\kappa_2`$ falls monotonically with the width,

| type | q2_K | q3_K | q4_K | q5_K | q6_K |
|---|---|---|---|---|---|
| $`\kappa_2`$ | 1.64e-3 | 4.38e-4 | 1.14e-4 | 2.84e-5 | 7.27e-6 |
| broken rows at the start, at the end | 1214, 153 | 151, 3 | 0, 0 | 0, 0 | 0, 0 |

These historical measurements do not predict the current search time or quality.

q2_K and q3_K are heavier: more broken rows and longer descents (stage 7 of layer 0 took about 40 s for q2_K against
about 11 s for q4_K in the same driver).

Time of one layer of Qwen4-35B-A3B (layer 3, 500 chunks of 512, 2 GPUs of sm_89 with 48 GB each), capture plus search, by stage. Gate and up
at q2_K and down at q3_K against q3_K and q4_K: the lower the type, the more broken rows and the longer the descent. The
third column is the same recipe as the second with the rule that a member of an output group searches only the broken rows
that have a violating token in its slice (stage 8; `OPTIQ_J_ALLROWS=1` turns it off).

| stage (weights) | q3_K / q4_K | q2_K / q3_K | q2_K / q3_K, slice rule |
|---|---|---|---|
| 1 (attention) | 17.3 s | 17.5 s | 19.2 s |
| 5 | 12.8 s | 12.6 s | 12.8 s |
| 7 (gate, up of the experts) | 23.2 s | 51.0 s | 50.5 s |
| 8 (down of the experts, shared expert, MoE output group) | 69.9 s | 509.6 s | 122.8 s |
| the whole layer | 143.0 s | 609.8 s | 224.5 s |
