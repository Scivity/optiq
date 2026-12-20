<!--
SPDX-FileCopyrightText: 2026 Ivan K
SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
See the repository LICENSING.md for mathematical and third-party material.
-->

# Architectures

An architecture is one folder, `tools/optiq/arch/<name>/arch.cpp`, with one table (`optiq_arch`, `arch/arch.h`):

| field | meaning |
|---|---|
| `names` | `general.architecture` values of the GGUF it serves |
| `stages` | weights per stage in graph order (names without `blk.<L>.` and `.weight`), and which stage is a MoE group |
| `out_node` | graph node of the stream that leaves layer $`L`$ (`<out_node>-<L>`) |
| `inject_node` | node overwritten with the carried stream when the graph starts above layer 0 |
| `moe_weights_node`, `shexp_gate_node` | selected-expert routing weights and shared expert gate (empty: ungated) |
| `mid_nodes`, `attention_writers`, `feedforward_writers` | residual insertion points and eligible raw writer projections |
| `hc_weight_node` | HC scatter weights; paired residual bases and raw block outputs provide the folded correction |
| `normalized_outputs` | direct RMSNorm consumers, row-group layouts, gate/V masks and epsilon |
| `direct_inputs` | explicit inputs of dot products and grouped weights outside ordinary matmul capture |
| `replay_prefix`, `blocks` | extra cross-layer state: replay the prefix or retain block inputs |
| `preserve_weights` | lookup/control tensors kept in their native representation |
| `residual_scaled`, `ffn_at_entry` | conversion to raw writer units and one-block-layer insertion points |

`arch/registry.cpp` includes the folders and looks an entry up by the architecture of the model; the layer driver and
`optiq-stage` take everything else from it.

The graph side is one helper, `src/models/optiq-cut.h`: `QS_START` / `QS_STOP` cut the graph to the layers $`[first, last]`$,
the stream entering $`first`$ is a node `optiq_in` that the tool overwrites from its eval callback, and the graph ends at
the output of layer $`last`$. In a graph builder this is three lines (`enter` after the embedding, the loop bounds, `leave`
after the loop); with the variables unset nothing changes.

The registry currently serves these GGUF architecture names. Stage definitions live in the linked source files;
stage numbers vary by architecture, and absent tensors are skipped.

| GGUF names | stage description |
|---|---|
| `qwen4exp` | [Qwen4](../tools/optiq/arch/qwen4exp/arch.cpp): PLE, HC mixers, attention/GDN, router, dense/MoE FFN |
| `qwen3`, `qwen35`, `qwen35moe` | [Qwen3/3.5](../tools/optiq/arch/qwen35/arch.cpp) |
| `qwen3moe`, `qwen3next` | [Qwen3 MoE](../tools/optiq/arch/qwen3moe/arch.cpp), [Qwen3Next](../tools/optiq/arch/qwen3next/arch.cpp) |
| `deepseek4`, `deepseek41` | [DeepSeek4](../tools/optiq/arch/deepseek4/arch.cpp), [DeepSeek4.1](../tools/optiq/arch/deepseek41/arch.cpp) |
| `deepseek2`, `mistral4`, `mistral-large4` | [DeepSeek2/Mistral4](../tools/optiq/arch/mistral4/arch.cpp), [Mistral Large4](../tools/optiq/arch/mistral_large4/arch.cpp) |
| `glm4moe`, `glm5-next` | [GLM4 MoE](../tools/optiq/arch/glm4_moe/arch.cpp), [GLM5 Next](../tools/optiq/arch/glm5_next/arch.cpp) |
| `granitemoe`, `hy_v4_flash`, `laguna` | [Granite MoE](../tools/optiq/arch/granite_moe/arch.cpp), [HY V4](../tools/optiq/arch/hy_v4_flash/arch.cpp), [Laguna](../tools/optiq/arch/laguna/arch.cpp) |
| `minimax-m2`, `minimax-m3`, `muse-glimmer` | [MiniMax M2](../tools/optiq/arch/minimax_m2/arch.cpp), [M3](../tools/optiq/arch/minimax_m3/arch.cpp), [Muse Glimmer](../tools/optiq/arch/muse_glimmer/arch.cpp) |
| `nemotron`, `nemotron_h`, `nemotron_h_moe` | [Nemotron](../tools/optiq/arch/nemotron/arch.cpp), [H](../tools/optiq/arch/nemotron_h/arch.cpp), [H MoE](../tools/optiq/arch/nemotron_h_moe/arch.cpp) |
| `phi3`, `phimoe` | [Phi3](../tools/optiq/arch/phi3/arch.cpp), [Phi MoE](../tools/optiq/arch/phimoe/arch.cpp) |
| `rwkv7`, `arwkv7` | [RWKV7](../tools/optiq/arch/rwkv7/arch.cpp), [ARWKV7](../tools/optiq/arch/arwkv7/arch.cpp), with a shared time-mix helper |
| `inkling2`, `inkling2_loop` | [Inkling2](../tools/optiq/arch/inkling2/arch.cpp) |
| `lfm2`, `lfm2moe`, `lfm3` | [Liquid LFM](../tools/optiq/arch/lfm/arch.cpp) |
| `gemma4` | [Gemma4](../tools/optiq/arch/gemma4/arch.cpp) |

Details that follow from the models:

- **Rows that are not whole super-blocks.** The K-quants store blocks of 256 inputs. A weight whose input width is not a
  multiple of 256 (Nemotron 3 Nano has 3136) is padded with zero channels to the next multiple, and the activations
  get the same zero channels, so the padded channels change neither the output error nor $`G`$. `llm_graph_context`
  pads the activation with zeros before a matmul whose weight is wider than it, so a model with padded rows runs.
- **Latent MoE.** When the routed experts work in a narrower space than the model (Nemotron: `ffn_latent_down` /
  `ffn_latent_up`), the group is scored at the latent output and the shared expert, which writes to the full width, is
  scored at its own output.
- **MTP / NextN blocks stay as they are.** The extra block after the last layer (the draft head for speculative decoding,
  `blk.<n_layer>.nextn.*` and its own attention and MoE) is not part of the main graph; the loader reports it as "unused
  tensor ... ignoring" and OptiQ does not touch it (it is small, and the acceptance rate of the drafted tokens depends on its accuracy).
- **Gemma 4 26B-A4B-it.** Its bf16 perplexity on wikitext is 22 653 (512 tokens) and one tensor in q6_K already gives a KL divergence of about 0.4:
  the instruction-tuned model is degenerate on plain text, so a comparison against bf16 on raw text does not tell its quantizations apart. All stages run.
- **Shared KV (Gemma 4).** The last layers of the small models read the KV cache of an earlier layer instead of
  computing their own. The graph of such a layer starts at the layer it reads from, and the stream entering that layer
  is kept from the sweep. Their `attn_k` / `attn_v` are not used by the graph and get the plain quantization.
- **Looped models (Inkling 2 Mini, `inkling2_loop`).** The core layers $`[s, e)`$ run $`P`$ times, once per pass, with the same
  weights, and the passes depend on each other through a bank of the earlier pass. Core stages build all passes in one
  graph from the carried prelude output. The driver maps each visit's cache slot back to its physical layer. The last
  pass exports the residual stream and block inputs needed by the suffix. Prelude and suffix layers can run in
  individual cuts. Cache slots follow the placement of their physical weights, so `-ts` splits the physical layers.
  See [The pipeline](pipeline.md) for reference capture and the second pass over core writers.
- **Attention residuals over blocks (Inkling 2).** A layer reads a learned mix of the inputs of the block starts
  (layers $`0, b, 2b, \dots`$, $`b`$ = `attn_res_block_size`) and of its own stream. The state between layers is therefore
  the stream plus those inputs: the driver keeps the streams entering the block starts and the cut graph takes them in
  nodes `optiq_blk<j>` next to `optiq_in`.
- **Per-layer inputs** (the embedding path of the small Gemma 4 models) are built from the embeddings, not from the
  carried stream; the cut injects after them.

## Adding an architecture

1. Its graph builder in `src/models`: include `optiq-cut.h`, `inpL = cut.enter(ctx0, inpL)` after the embedding, loop
   `for (int il = cut.first; il < cut.end(n_layer); ++il)`, `if (cut.leave(gf, res, inpL)) return;` after the loop.
   Note the cb name of the stream that leaves a layer.
2. `tools/optiq/arch/<name>/arch.cpp`: the table above (list the weights per stage in the order the graph reads them).
   Declare direct normalization consumers, raw residual writers, explicit dot-product inputs and native lookup/control tensors.
   For extra inter-layer dependencies use `replay_prefix`; HC corrections require paired base/output observers and scatter weights.
3. Add it to `arch/registry.cpp`.
