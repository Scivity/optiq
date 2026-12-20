<!--
SPDX-FileCopyrightText: 2026 Ivan K
SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
See the repository LICENSING.md for mathematical and third-party material.
-->

# optiq-quality

`optiq-quality` measures how far a quantized model is from its reference, position by position, and reports TV, CVaR and LDD,
the chance that a whole answer stays on the path of the reference, and the tokens that changed. The reference writes the continuation (by default of 150 built-in chat prompts in
25 languages, the answers of an instruct model; of your own prompts, or of windows of a text, which is what a base model takes), and every quantized model is
compared with it at every position of the continuation, not teacher-forced on a dataset as perplexity and KL divergence are. It needs nothing of the architecture
but llama.cpp: the logits, the state the last layer hands to the vocabulary, and the output matrix.

- [Run](#run)
- [Comparison image](#comparison-image)
- [Why not perplexity and KL divergence](#why-not-perplexity-and-kl-divergence)
- [How it measures](#how-it-measures)
- [The numbers](#the-numbers)
- [The tokens that changed](#the-tokens-that-changed)
- [Output](#output)
- [Files](#files)
- [Requirements](#requirements)

## Run

```bash
optiq-quality --ref-model model-bf16.gguf -m model-Q4_K_M.gguf -ngl 99
```

The reference model (`--ref-model`) is the one the quantization started from; `-m` is what is measured, and may be given several times
(`-m a.gguf -m b.gguf`). One model prints the full output, several print the tables. `--gen 256` is the length of the answer; `--out name`
writes every position of every model to `name.<model>.tsv`. The other options are those of `llama-perplexity` (`-ngl`, `-ts`, `-ot`).

What the reference continues is, without more options, **150 chat prompts built into the tool** (`tools/optiq/quality/prompts.txt`): 25 languages and the usual
kinds of tasks (explanations, code in Python, C++, SQL, Rust, JavaScript and bash, arithmetic and logic, translation, summaries, extraction to JSON,
classification, rewriting, short creative writing, advice). Each prompt is rendered as a user message by the chat template of the model, up to the start of the answer, and the
reference continues the answer greedily; the prefixes are of different lengths, up to `--prefix` tokens (256; a longer prompt is left out and said so).

```bash
optiq-quality --ref-model model-bf16.gguf --prompts my-prompts.txt -m model-Q4_K_M.gguf     # your prompts, one on a line (\n is a new line)
optiq-quality --ref-model model-bf16.gguf -f corpus.txt -m model-Q4_K_M.gguf                # windows of a text: --n-seq of --prefix tokens each, no template
```

`--n-seq` is the most prompts or windows taken (all the prompts of a file by default, 64 windows of a text).

The reference is made for the run and dropped at the end. To keep it, name a file:

```bash
optiq-quality --ref-model model-bf16.gguf --ref ref.qref -m model-Q4_K_M.gguf     # makes ref.qref
optiq-quality --ref ref.qref -m model-Q8_0.gguf                                   # uses it: no prompts, no bf16 model
```

A run with `--ref` that finds the file (made for the same prompts or text, windows and `--ref-tail`) uses it without loading the reference model.

## Comparison image

After the evaluation `optiq-quality` calls `plot-quality.py`, which draws the image from the summary; no options are needed.

```sh
python3 -m pip install -r requirements/requirements-optiq-quality-plot.txt
optiq-quality --ref-model model-bf16.gguf --ref ref.qref \
  -m model-Q4_K_M.gguf -m model-Q8_0.gguf -ngl 99 --out logs/quality
```

This writes `logs/quality.<model>.tsv` per model, the summary tables to `logs/quality.summary.log` and the image to `logs/quality.png` (without `--out`:
`optiq-quality.summary.log` and `optiq-quality.png` in the current directory). The summary can be drawn again, or several single-model logs of the same reference put in one image:

```sh
python3 tools/optiq/quality/plot-quality.py quality.log -o comparison.png
python3 tools/optiq/quality/plot-quality.py q4.log q8.log -o comparison.png
```

The image has six charts: preserved continuations, the chance that a whole answer stays on the path of BF16 (from the answer nats below, per a million, a billion, ... answers),
CVaR 10 % and 1 % TV, geomean LDD and confident flips; and a table of sizes and token changes against BF16 (row 00). A bar is the number written next to it, from 0, on a linear axis.
A bracket is the change of that number against the stock quant of the same format (`OptiQ-AD-Q4_K_M` against `AD-Q4_K_M`): a ratio where higher is better (preserved continuations,
the chance to stay on the path), a relative change for the others. The arrow in a title says which way is better. The quants are numbered by descending bpw. The logo, the
background and the palette are those of `img/logo.png`. Python 3.10 or newer.

<!-- BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K). -->

## Why not perplexity and KL divergence

Perplexity and KL divergence on a text are the standard checks of a quantization, and they answer a narrower question than the
one asked of a quantizer.

**They are the expected quadratic loss.** If the weights are perturbed, the logits of a position move by $`\delta`$, and the change of the
loss on a text that the model predicts well is, in expectation, of the second order (the first-order term has zero mean):

```math
\Delta L \;\approx\; \tfrac12\,\mathbb{E}\big[\delta^\top(\mathrm{diag}\,p - pp^\top)\,\delta\big] \;=\; \mathrm{KL}(p\,\|\,q)\ \text{to second order.}
```

So the change of perplexity is the mean KL divergence, and both are the mean of a quadratic form taken with the frequencies of the
tokens of the text. Two quantizations with the same quadratic error cannot be told apart by them, however differently the error is
distributed. What they leave out is what a quantizer is also judged by: the rare positions where the perturbation is no longer small,
the discrete decisions inside the network (which expert, which sign of a gate, which token) that change there, and the tokens the
text seldom contains.

**They average a heavy tail.** On Qwen4-35B-A3B at 5.4 to 5.7 bits per weight (three files, one of them the stock `AD-Q4_K_M`) the mean
KL divergence against the bf16 logits is 0.051 to 0.053, the median 0.014 to 0.016 and the 99.9th percentile 1.7 to 2.2. The mean belongs to a
few positions, and the typical position sits in the noise. Perplexity is worse: the stock `AD-Q4_K_M` (5.47 bpw) and two OptiQ files (5.69 and
5.43 bpw) have 7.4964, 7.4947 and 7.5023 on WikiText-2 against 7.5013 for bf16, each with an error of 0.052, and that error is not paired.

**KL divergence is unbounded and teacher-forced.** It grows without limit where the quantized model gives a token the reference
considers plausible a probability near zero, which measures the tail of the vocabulary and not a decision. And the text is fixed:
what is measured is the quantized model predicting a human text, not what it does with its own continuation.

`optiq-quality` keeps the setup that makes the comparison fair (the same tokens in both models) and changes the rest: the comparison
is of the distributions and of the state before the vocabulary, bounded and with a meaning of its own, every position is kept (nothing
is averaged before it is written), the tail is reported as the tail (CVaR), and the continuation is the reference's own.

## How it measures

1. **Reference.** The reference model takes a window of `--prefix` tokens (256 by default) from a corpus, or a chat prompt (`--prompts`), and continues it greedily
   for `--gen` tokens (256). For each of the generated positions it keeps the logits, the state before the vocabulary (below) and the
   distance of that state to the nearest decision boundary (the room, below). `--n-seq` windows are taken, evenly spaced over the corpus.
   The answer ends at the first end token of the reference (that position is measured, what follows is not), and every prompt weighs one,
   whatever the length of its answer.
2. **Quantized model.** It is fed the same tokens (the prefix and the reference's own continuation) and its logits and state at every
   generated position are compared with the reference's.

The two models are compared on the same context, because their logits can only be compared on it: once they have picked different
tokens, the contexts differ and the logits no longer answer the same question. The reference therefore drives the continuation, and
what is asked at every position is "given what the reference has written so far, how far is the quantized model from it".

## The numbers

Notation for one position: $`p`$ and $`q`$ are the next-token distributions of the reference and of the quantized model (softmax of the
logits $`z`$ and $`\hat z`$), $`a = \arg\max_j z_j`$ is the reference's token, $`h`$ and $`\hat h`$ are the states before the vocabulary.

### TV

```math
\mathrm{TV} = \tfrac12 \sum_j |p_j - q_j|, \qquad \text{reported as the mean over the positions, in percent.}
```

It is the probability that the two models pick different tokens when their draws are coupled optimally: 5 % means that on one
position in twenty the quantized model, sampling, can end up elsewhere than the reference. It is bounded between 0 and 100 %, it does
not blow up where one of the probabilities is near zero, and it does not charge a position where two almost equal tokens swap
places. Pinsker's inequality, $`\mathrm{TV} \le \sqrt{\mathrm{KL}/2}`$, relates it to the KL divergence.

### CVaR

```math
\mathrm{CVaR}_{\alpha} = \frac{1}{k}\sum_{i=N-k+1}^{N} \mathrm{TV}_{(i)}, \qquad k = \lceil \alpha N \rceil,
```

with $`\mathrm{TV}_{(i)}`$ the TV values of the $`N`$ positions in increasing order: the mean of the worst $`\alpha`$ of the positions, in percent. Every prompt weighs one (the weight of a position is one over the length of its answer), so $`k`$ is a share of the total weight, and the position on the boundary counts for its part. The table has two levels, 10 % and 1 %
(the detailed output also has 0.1 %). With $`\alpha = 1`$ it is the mean TV.

**CVaR 1 %** reads as "when the quantized model is bad, it is this bad": 90 % means that in the worst hundredth of the positions it picks another token than the reference with a
probability of 90 %. It is the rare failures, and for a badly damaged model it saturates near 100 %, where it no longer separates files.

**CVaR 10 %** is the worst tenth: a share of the positions large enough to be steady (its error is about a third of that of CVaR 1 %) and not yet saturated where CVaR 1 % is. Next to the mean it
tells whether the damage is concentrated or everywhere: a mean of 8.8 % with a CVaR 10 % of 33 % is a model that is hurt in part of the positions, a mean of 36 % with 89 % is one that is
hurt in nearly all.

### TV and CVaR as geometric means

A mean of TV is a mean of a probability, bounded by 1, and it adds the positions up. What accumulates along an answer is not a sum but a
product: with $`o_t = 1 - \mathrm{TV}_t`$ the overlap of the two distributions at a position, the chance that the quantized model, coupled with
the reference as tightly as possible, stays on the reference's path through $`L`$ positions is $`\prod_t o_t`$, along the reference's own
continuation. The mean that belongs to a product is the geometric one, and it is read as perplexity is:

```math
\mathrm{TV}_\times = \exp\Big(\frac1N\sum_t -\ln o_t\Big), \qquad
\mathrm{CVaR}_{\alpha,\times} = \exp\big(\mathrm{CVaR}_\alpha(-\ln o_t)\big),
```

with $`o_t`$ floored at $`10^{-6}`$. 1 is the reference; 1.07 means that the answer keeps $`1.07^{-1}`$ of its overlap per position on
average, and over $`L`$ positions the chance of staying on the path is $`\mathrm{TV}_\times^{-L}`$: a small difference of the factor is a large
one of the continuation, which is what **preserved continuations** counts directly (the prompts whose answer has no changed token at a position
where the reference led by 1 nat or more). The tables have these next to the percentages.

**Answer nats** is that product for a whole answer: the sum of $`-\ln o_t`$ over the positions of an answer, averaged over the answers. $`e^{-x}`$ is the chance
that the quantized model, coupled with the reference, does not leave its path in the whole answer, so the difference of two files is a ratio of chances
and not a few percent: 16.96 against 18.94 nats on Qwen4-35B-A3B is an answer that is $`e^{1.98} \approx 7.2`$ times likelier to stay on the path of bf16. Like the perplexity of
a sequence, it is an exponent of a summed loss, and it is read in the same way, the lower the better, 0 for the reference.

### LDD

The logit distance delta measures the move of the state against its room. The last layer of a model hands a vector $`h \in \mathbb{R}^D`$
(after the final norm) to the vocabulary, and the output matrix with rows $`u_j`$ turns it into the logits $`z_j = u_j \cdot h\,(+ b_j)`$. The
token is the one that wins. The state $`h`$ of the reference lies inside the cell of its token $`a`$, and the nearest boundary of the cell is
where some token $`j`$ ties with $`a`$, at the distance

```math
\rho \;=\; \min_{j \ne a}\; \frac{z_a - z_j}{\lVert u_a - u_j \rVert_2}
```

from $`h`$ (the margin of the token over the distance in the state space that one unit of margin costs). The quantized model has moved
the state to $`\hat h`$, and

```math
\mathrm{LDD}_t = \frac{\lVert \hat h - h \rVert_2}{\rho}, \qquad
\mathrm{LDD} = \exp\Big(\frac1N \sum_t \ln \max(\mathrm{LDD}_t,\,10^{-12})\Big).
```

It is the share of the way to the nearest change of the token that the state has covered. The number reported is the geometric mean over
the positions (like perplexity, an exponential of a mean of logarithms), because the ratio has a long tail and an arithmetic mean
would belong to a few positions; the detailed output has the median, the percentiles, CVaR and the share of positions below 1.

**What it guarantees.** $`|(u_j - u_a)\cdot(\hat h - h)| \le \lVert u_j - u_a\rVert\,\lVert \hat h - h\rVert`$, so a state that has moved
less than $`\rho`$ cannot have crossed any boundary: **at a position with $`\mathrm{LDD}_t < 1`$ the token cannot have changed**, whatever the
direction of the error. At a position above 1 it can. The minimum is taken over every token of the vocabulary (a token far from the top in
logits can still have the nearest boundary, when its row lies close to the row of the top token); the search is exact, and skips only
tokens whose bound $`\lVert u_a - u_j\rVert \le \lVert u_a\rVert + \lVert u_j\rVert`$ cannot beat the best found.

Two properties follow. LDD is a distance between two vectors in the space of the model, divided by a distance in the same space, so it
is a pure number and does not depend on the size of the vocabulary or on the scale of the logits. And it is measured before the
vocabulary has chosen anything: it does not need the quantized model to flip a token to see that it moved.

**Scope.** The guarantee is for the move of the state under the reference's output matrix. The error of a quantized output matrix,
$`(\hat u_j - u_j)\cdot\hat h`$, is not in $`\lVert \hat h - h\rVert`$.

<!-- END mathematical exposition. -->

## The tokens that changed

The second table counts what changed and how much the rest moved.

| Field | Meaning |
|---|---|
| Flipped | the positions where the quantized model's greedy token differs from the reference's, as `n / N` and in percent. |
| of them margin ≥ 1 | the flips among the positions where the reference was confident: its top token led the second by $`z_a - z_b \ge 1`$ nat. A flip between two near-equal tokens is cheap, one at a large margin is a real error. The denominator is the number of such positions. |
| Mean \|Δp\| | $`\Delta p = q_a - p_a`$ is what the quantized model gives to the reference's token more (or less) than the reference; the table gives the mean of its absolute value over every position of the answer, in percentage points of probability. |
| CVaR 1 % Δp | the mean of the worst 1 % of the probability the model took from the reference's token, $`\max(p_a - q_a, 0)`$, over the same positions, as a negative number (−24 means that in the worst hundredth the reference's token lost 24 points of probability). |

The detailed output of one run also has the root mean square of Δp.

## Output

One run prints a header with the quantizer, the main numbers with their errors, and the detail:

```text
====== optiq-quality: model against 16 sequences, up to 256 positions each (the answer ends at its end token) = 4096 positions, prefix 256 tokens ======
Quantizer     : OptiQ (version 1), 486 tensors with searched rows [q4_K:60 q5_K:42 q6_K:14 q8_0:370], https://github.com/srose69/optiq
Mean    TV    :   ... ± ... %
CVaR 10% TV   :   ... ± ... %
CVaR 1% TV    :   ... ± ... %
Geomean LDD   :   ... ± ... x
TV x          :   ... ± ... x
CVaR 10% TV x :   ... ± ... x
CVaR 1% TV x  :   ... ± ... x
Answer nats   :   ... ± ...   (e^-x is the chance that an answer stays on the reference's path)
```

followed by the blocks TV (mean, CVaR at 1 % and 0.1 %, maximum, percentiles, median), LDD (the same, and the share of positions below 1 with the
number of those that changed the token, which should be 0), the token statistics (same top token, flipped tokens, flipped at a margin of 1 nat or
more) and Δp.

**Quantizer.** An export made with `llama-quantize --optiq-dir` writes `general.quantized_by`, `quantize.optiq.version`,
`quantize.optiq.tensors` (the tensors whose rows came from the search), `quantize.optiq.types` (their types) and
`quantize.optiq.repo_url` into the GGUF; `optiq-quality` reads them. A file without them is reported as stock ggml. The tensors that are
OptiQ's are not marked one by one in the file, only counted.

**±.** The standard deviation of the statistic over 200 bootstrap resamples of the **sequences** (the positions of one sequence are not
independent of each other, so the sequences are the unit).

**GiB and bpw.** `llama_model_size` and `8 * llama_model_size / llama_model_n_params`: all tensors, the embeddings included.

With several `-m` the run ends with three tables (the percentages, the geometric means with the answer nats, the flipped tokens) and the count of preserved continuations of every model. This is the first one (Qwen3-0.6B against its bf16 reference, 16 windows of a text, 4096 positions):

```text
model             quantizer         GiB     bpw            Mean TV        CVaR 10% TV         CVaR 1% TV          Geomean LDD       Same top %
Qwen3-0.6B-BF16   stock           1.400  16.001    0.0087 ± 0.0008    0.0398 ± 0.0030    0.0810 ± 0.0068     0.0086 ±  0.0008  100.000 ± 0.000
Qwen3-0.6B-Q8_0   stock           0.744   8.502    1.0132 ± 0.0906    4.2290 ± 0.1863    7.7331 ± 0.5062     1.0925 ±  0.1005   99.023 ± 0.190
Qwen3-0.6B-Q4_K_M stock           0.445   5.090    5.2131 ± 0.4364   21.8514 ± 0.9516   37.6396 ± 2.0108     5.7286 ±  0.5121   94.751 ± 0.716
Qwen3-0.6B-Q2_K   stock           0.318   3.633   18.2204 ± 1.5245   66.4096 ± 1.7554   90.8796 ± 3.5065    18.6950 ±  1.8203   84.302 ± 1.904
```

The BF16 row is the bf16 model measured against its own reference: the floor of the measurement (the reference is made by decoding one token
at a time, the comparison by a batch, which differ in the last digits). Everything above the floor is the quantization.

## Files

New reference files end with an optional 24-byte footer: `QREFSIZE` (8 bytes), tensor bytes (`uint64`) and parameter count (`uint64`).
Older readers ignore it; older files without it remain readable.

**The reference file** (`--ref`, magic `QLTYREF8`): six `int32` (vocabulary $`V`$, prefix, gen, sequences, state size $`D`$, mode), a `double` (`--ref-tail`) and a `uint64` key
(the corpus, the windows, the tail and the model). Then, per mode:

- **Mode 1, the logits are projected.** The logits of a model are $`z = Uh`$ (the output matrix times the state), so the file keeps the states and the matrix once, and the logits of
  the reference are made when they are needed, for the positions of a sequence in one batch (one matrix product, on the GPU if there is one). After the header: the type of the output
  matrix (`int32`), its size (`uint64`) and its bytes as they are in the model; then for each sequence the length of the prefix (`int32`), the prefix tokens and the generated tokens (`int32` each), the states
  (`float32`, gen × $`D`$) and the room $`\rho`$ (`float32`, gen). The states are 8 KB per position at $`D = 2048`$; the matrix is 1 GB for a vocabulary of 248 320 tokens in bf16.
  This is exact: for 16 sequences of Qwen3-0.6B the file is 328 MB (311 MB of them the matrix), against 2.5 GB for the logits of every position, and the TV of Q4_K_M is 5.2131 % in both.
- **Mode 0, the logits are kept.** For a model whose logits are not $`Uh`$ (it scales them, adds a bias or caps them, as the Gemma models do with a tanh) the file keeps the logits of
  each position: the largest ones until the probability left out is at most `--ref-tail` (1e-4 by default), and the log of the sum of exp over the whole vocabulary, so that $`p`$ of every kept token
  and the mass $`p_{rest}`$ of the others are known. TV is summed over the kept tokens and the rest counts as $`|q_{rest} - p_{rest}|`$: exact when both put the rest of their mass on the same
  tokens, and off by at most $`p_{rest} \le`$ `--ref-tail` in any case (the detailed output prints the largest $`p_{rest}`$ it met). Here a confident position keeps a few tokens and a flat one
  thousands: 465 MB at 1e-4 and 139 MB at 1e-3 for the same 16 sequences.

The mode is chosen when the reference is made: at the first prefix the total variation distance between the softmax of the logits and the softmax of $`Uh`$ is measured, and the logits are taken as projected if it is below 2e-4, the level of the floor of the measurement (it is 5e-7 for Qwen3-0.6B; the logits of one token can still be off by 0.03 where a backend multiplies in half precision, which is why it is the distribution that is judged).

**`name.<model>.tsv`** (`--out name`): one line per position, `seq`, `pos`, `flip` (0 or 1), `tv`, `ldd`, `move` (the distance $`\lVert\hat h - h\rVert`$), `rho`,
`margin` and `dp` (`tv` and `dp` as fractions of 1, not in percent).

## Requirements

- The reference is the model the quantization started from: the same tokenizer and vocabulary. The vocabulary size and the size of the state
  are checked.
- The output matrix is `output.weight`, or `token_embd.weight` when it is tied.
- The error shown is over the sequences; the built-in set has 150 prompts.
- With `-f`, the text has to hold `--n-seq` windows of `--prefix` tokens.
