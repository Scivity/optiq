# The pipeline

`optiq-layer` loads the model once and quantizes layer by layer.

1. **Sample set.** The protected set is the whole vocabulary, not a corpus (a corpus is a special case of it, and tokens
   cannot be weighted by frequency). Sequences of tokens cut from a stream of random permutations of the vocabulary (control and
   end-of-generation tokens excluded, BOS in front), so every token of it appears once before any token appears twice; by default
   there are enough of them to cover the whole vocabulary once (`--ol-seqs N` sets a number of your own), plus `--ol-chunks` chunks of a text
   file, all of length `-c`. Every position of every sequence is one sample of the state the layer sees. For a vocabulary of 65 536 tokens and
   chunks of 512 this is 128 random sequences, with 20 chunks of text 148 sequences, 75 776 tokens.
2. **Carried stream and reference.** Normally the quantized residual from layer L-1 is injected at the architecture's
   input node. Its BF16 distance from the vanilla stream is carried contiguously. Each stage captures Aq, then Av with
   the current layer's original weights restored. Positional differences are subtracted in FP32 before BF16 compression;
   reference snapshots and saved rows are retained only for the current layer. `--ol-no-vanilla` disables this reference.
   Architectures with extra cross-layer state replay the quantized prefix from embeddings instead of injecting one stream.
   Vanilla reference is disabled for prefix replay, looped/block-residual graphs and cross-layer KV reads.
3. **Stages in graph order.** The weights of a layer are quantized in the order the graph uses them, and *earlier
   stages are already swapped into the loaded model* when the inputs of a later stage are captured. A stage holds
   weights none of which reads the output of another; it scores each weight at its own output, except a MoE group,
   which is scored at the MoE output as one [output group](../README.md#output-groups-the-moe-down-projection). The stages of each
   architecture are listed in [Architectures](../README.md#architectures); a layer skips the weights it does not have.
4. **Capture.** Before each stage the layer is run over the whole sample set and the inputs of the stage's matmuls are
   copied into bounded RAM storage or temporary file mappings. The observer callback returns `false` as soon as the stage has what it
   needs and ggml aborts the rest of the graph with `GGML_STATUS_ABORTED`, which the driver accepts as an intentional stop. Weights fed by the same graph node (gate and up of an expert) share one dump. The dumps
   and the carried streams share the RAM budget ([Memory and transfers](engine.md#memory-and-transfers)). Noncontiguous, typed and batched
   matrix-bank inputs are packed into token-major/group-minor rows, preserving routing and sequence positions.
5. **Quantize and swap.** The engine returns raw ggml rows; they are written into the loaded model's tensors, and the
   next stage and layer see them. Rows are also written to `--ol-out/<tensor>.q`.
6. The weights of the next layer (bf16 to float and the plain quantization, which does not depend on activations) are
   prepared by a background thread while the GPU works on this one.

The result of a run is a set of raw row files `<tensor>.q`; `llama-quantize --optiq-dir` assembles them into a GGUF (step 5 of [Step by step](../README.md#step-by-step)).

**Reference geometry.** Eligible raw residual writers add the incoming residual distance S to the input-drift pull.
HC writers fold the paired additive residual bases, both sets of scatter weights and the reference block output into
raw writer units. The fold minimizes the multi-stream squared error for one token; the varying squared norm of the
scatter weights is not used as a token weight in the search. Constant residual multipliers are handled in writer units.

For projections consumed directly by RMSNorm, the pull target is projected onto the positive reference ray in each
declared head/channel group. Projection is recomputed on surviving coordinates after clipping, until the mask stops
changing. Small norms and nonpositive correlations retain the ordinary target. Gate and unnormalized V groups are
excluded by explicit layout masks. This is a projected pull, not a full Jacobian metric. Post-norm/convolution writers
without a raw additive residual mapping do not receive S.

Each reference-enabled carry writes `L<layer>.drift.json`: relative, radial, perpendicular and unit-gamma full-stream
RMSNorm distances, with separate first/non-first quantiles and the actual first-token share of the top 0.1% tail.
These diagnostics do not change the search objective and do not include learned RMSNorm gamma.
