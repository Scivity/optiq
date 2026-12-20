<!--
SPDX-FileCopyrightText: 2026 Ivan K
SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
See the repository LICENSING.md for mathematical and third-party material.
-->

# Engine implementation

`tools/optiq/stage/optiq-engine.cu`, driven by `optiq-stage.cpp`.

<!-- BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K). -->

- **One block per row** for the descent. Non-grid rows of 512, 1024, 2048 and 4096 weights use `k_k2_reg` when its shared-memory request fits:
  a thread owns groups of four consecutive weights (`float4` loads of $`G`$, $`G_{jj}`$, $`G_{bb}`$), keeps $`g`$, the
  effective step $`d(\ell - o_s)`$ and $`w_q = G_{jj}(q - o_q)`$ in registers and the four codes of a group in one 32-bit
  register; $`G_{ii}`$ and the block sums of $`G_{jj}`$ are in shared memory. All indices are 32-bit. Other widths use the
  plain kernel `k_k2_descent`. A move is evaluated with warp shuffles and ping-pong shared slots, so a tier-1 move
  needs few barriers.
- **Tier 2 without a matrix-vector product.** For a multiplier $`\ell_j`$ both $`u^{\top}g`$ and $`u^{\top}G_{jj}u`$ reduce
  to segmented sums over the sub-block of $`(q-o_q)\,g`$ and $`(q-o_q)\,w_q`$; for $`m_j`$ to $`\sum g`$ and the sum of the
  entries of $`G_{jj}`$. Tier 3 reads $`w_d = G_{bb}u_d`$ and $`w_m = G_{bb}u_m`$, which the moves maintain incrementally;
  for rows of 512 weights the vectors $`z = G_{:,b}u`$ are kept in shared memory, so an fp16 move updates $`g`$ with one
  vector instead of 256 rows of $`G`$.
<!-- END mathematical exposition. -->

- **Host.** Every worker thread has its own default stream (`--default-stream per-thread`), cuBLAS handle and cached
  device state; memory comes from the stream-ordered pool (`cudaMallocAsync`, no device-wide synchronisation on
  free). The expert path defaults to four workers per device. The output-group path admits concurrent shards according
  to the available host and device memory.
  The gate and up tensors of one expert share one upload of $`A`$ and one Gram matrix.
- **MoE group stages** give every GPU its share of the rows of the group (equal, or in proportion to the memory that fits; when it
  does not fit, more shards run one after another), so the input rows of an expert cross the PCIe bus once per pass: two
  passes build the group (its bf16 output, for the row sizes $`t_r`$, then the error of the starts) and two sweeps search.
  The host side of a member (gather on all cores, imatrix start, its error) runs `OPTIQ_AHEAD` members ahead of the device.
- **Gram matrices** are built with cuBLAS SGEMM in fp32 with the $`1/T_O`$ normalisation (shrunk as described next for slices with $`T < n`$); reductions that feed the
  saddle points use two-float compensated sums.
<!-- BEGIN mathematical exposition (OptiQ-RG-1.0, Section 3, copyright 2026 Ivan K). -->

- **Shrinkage of $`G`$ for slices that few tokens reach.** With $`T < n`$ tokens $`G`$ has rank at most $`T`$: $`\kappa_2`$ is blind to
  the directions outside the span of the tokens, and a move along one of them costs nothing (an fp16 scale can run
  away to a value that is exact on the sample and meaningless elsewhere). For such slices $`G`$ is replaced by
  $`G_{\mathrm{eff}} = (1-\rho)\,G + \rho\,\mathrm{diag}(G)`$ with the Ledoit-Wolf intensity $`\rho`$ of the estimator of
  $`S = (c \circ A)^{\top}(c \circ A)/T`$ (the summed sampling variances of its off-diagonal entries over their squared
  size; $`\rho = 1`$ for one token), a closed form without tuned constants. Slices with $`T \ge n`$ keep the exact $`G`$.

<!-- END mathematical exposition. -->

## Memory and transfers

- **Budget.** The RAM budget `OPTIQ_RAM_MB` covers stage dumps, carried streams and pinned staging for the lifetime of
  its cached buffers. It defaults to 75% of the memory available at startup, subject to cgroup headroom. Eligible
  buffers that cannot fit use unlinked scratch mappings in `OPTIQ_OFFLOAD_DIR`. File space is reserved up front.
  Large freed blocks can be pooled and their full payload pages discarded with `MADV_DONTNEED`.
- **Layer weights.** By default, layer weights stay on the host until the current graph needs them on a GPU. The cut
  also limits which layers allocate KV and recurrent state. Set `OPTIQ_RESIDENT=0` to use the usual llama placement.
- **Reserve.** When the memory that is really available falls below a
  reserve (`OPTIQ_RAM_RESERVE_MB`, default the larger of 8 GiB and a twelfth of the memory) the kernel evicts the code and the
  libraries of the process and everything stops, and a hypervisor or a container kills what exceeds its limit, so the reserve is
  never handed out, and the process as a whole stays under a ceiling (`OPTIQ_RAM_CEILING_MB`, default 80% of the memory the
  machine reports: a container shows no limit of the hypervisor above it, which can kill the machine at a footprint that the
  system calls available): a buffer that would use the reserve or the ceiling goes to a file, the input rows of an expert and the members of the MoE group are
  taken under a reservation (`OPTIQ_RAM_WAIT_S`, default 120, after which a waiting one goes on and says so; what is only
  prepared ahead is not taken when it does not fit), and a monitor thread gives the pool and the heap back whenever the
  available memory is below the reserve. If it stays below a quarter of the reserve for `OPTIQ_RAM_ABORT_S` seconds (default 30;
  0 turns it off) the run stops itself at the next batch, expert or member and says how to continue (`--ol-from` and
  `--ol-load-rows`): the rows of the finished layers are on disk, and a stop of the run costs one layer, a kill of the machine
  costs the run.
- **Allocator.** glibc keeps what a thread freed in the arena of that thread, and with a thread per member and blocks of
  1-32 MiB the process grew by gigabytes per layer. A block of 1 MiB or more gets its own mapping (the threshold is fixed:
  glibc raises it to 32 MiB by itself), the arenas are few, and the heap is trimmed at the end of every stage
  (`OPTIQ_MALLOC_TUNE=0` leaves glibc as it is). The log has a `memory:` line at the start of every stage and layer: resident
  anonymous memory, the budget and its pooled part, what malloc holds and what it keeps free, what is available.
- **Carried stream.** In the pass that makes the stream of the next layer, a sequence of the stream that enters is freed as soon as
  its batch has been decoded, so the two streams are not both resident.
- **Sizing.** At width 8192, an FP32 carried stream uses 32 KiB per token and a single BF16 activation row uses
  16 KiB. Dense search inputs are normally narrowed after reference pairing and widened on the GPU. Use
  `OPTIQ_A16=0` to keep those inputs in FP32.
- **Capture.** The decoder copies a tensor into one of two pinned buffers and goes on; a writer thread moves it into the
  dump through a pool of copy workers (`OPTIQ_COPY_THREADS`), and the carried stream of the next batch is prepared on another
  thread while the GPU decodes. Only the decoder touches the llama context, and every accepted write is drained before the
  stage is quantized.
- **Transfers.** An activation matrix that does not fit the GPU next to the model is read in tiles through two slots (the
  next tile is copied while the previous one is used). One of 4 GiB or more is registered with the driver once per block and
  read in place by the DMA engine, at the rate of the PCIe link: no staging copy on the CPU, which both GPUs would share the
  memory bandwidth of the host for. The Gram matrix, the gradients and the tail objective still run over
  all tokens, and the error of a row keeps all of them.
- **Device memory.** The stream-ordered pool keeps at most `OPTIQ_POOL_KEEP_MB` of what was freed; the transfer slots of a
  thread live between calls (`cudaHostAlloc` and `cudaFree` synchronise the whole device); every temporary is released on
  the error paths. The engine takes one search workspace per GPU at a time, from what the GPU has free at that moment; a call
  that fails for want of device memory (it can be gone between the measurement and the request) is run again with half of the
  workspace, up to three times, which streams the matrix in tiles and batches the output rows finer. A group member
  can be retried if it has left the group error untouched or if its previous contribution was restored.
