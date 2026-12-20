<!--
SPDX-FileCopyrightText: 2026 Ivan K
SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
See the repository LICENSING.md for mathematical and third-party material.
-->

# Verification

- Layouts of all supported K, legacy and IQ types against ggml (`optiq-fmt-test`): byte-exact unpack and repack, rebuilt weights equal to ggml's dequantization.
- Output group against the engine (`OPTIQ_CHECK=1`): relative difference of $`\kappa_2`$ about $`10^{-14}`$.
- Batched decode (`--ol-par 4`) against one sequence per decode: $`\kappa_2`$ of layer 1 equal to about $`10^{-3}`$.
- Historical real-model checks covered the following models and layer ranges; registration alone does not imply a full
  model run. Rows were loaded back into `llama-perplexity` through `OPTIQ_SWAP_DIR`: Qwen3 0.6B (layer 0), Qwen3.8 (layer 0), Qwen3.5-4B and 9B (layers 0-3),
  Qwen3.5-35B-A3B (0-3), Nemotron 3 Nano 4B with padded rows (0-5), Nemotron 3.5 Lightning 30B-A3B (0-4), Gemma 4 E2B with
  shared KV (13-17), Gemma 4 26B-A4B (0-2) and Inkling 2 Mini, a looped model (5-8). The LFM models were run whole,
  all layers, with the export.
- `optiq-quality`: bf16 against its own reference is the floor of the measurement (TV 0.009 %, LDD 0.009 x, no flipped token); no token changed at any of the 8448 positions with LDD below 1 (Qwen3-0.6B, bf16 and Q8_0 to IQ2_M); the reference made of the states and the output matrix gives the same TV as the logits it replaces (5.2131 % for Q4_K_M both ways); the answer of the reference ends at its end token, and every prompt weighs one.
