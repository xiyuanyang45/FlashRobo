# TP2 extension of PEAR's decode megakernel: design

PEAR's open-source decode megakernel (`pear/models/qwen3_5/deploy/blackwell/nvfp4` in
[mit-han-lab/pear](https://github.com/mit-han-lab/pear), commit `b8dbee6`) runs one whole decode / verify step of
Qwen3.8-27B (NVFP4) as one persistent kernel on one GPU. It already includes the in-kernel speculative sampler and the
fused DFlash draft. We extended it to tensor parallelism 2 (two B300s over NVLink). This file describes what changes
for TP2 and why. Code comments in the patches call this document `TP2_CONTRACT.md`. They also name three work
packages: A = per-rank shapes, B = FIN exchange, C = host side.

## Goal and rules

- Single-request decode with DFlash multi-token prediction for FlashRobo-27B-NVFP4 (ModelOpt mixed precision: NVFP4
  MLP and `lm_head`, FP8 attention and GDN projections, the same format as `nvidia/Qwen3.8-27B-NVFP4`) and the
  FlashRobo DFlash2 drafter, faster than one GPU can stream the weights.
- TP1 stays as it is. Every TP2 change is gated on `tp_size == 2` / `PEAR_TP == 2`, and the default compile constants
  are PEAR's values. The three bug fixes in patch 0005 are the exception: they also change TP1 code paths (see the
  patch header).

## Model (text config)

Hidden 5120, intermediate 17408, vocab 248320, 64 layers (every 4th is full attention). Attention: 24 query heads and
4 KV heads of 256. Gated DeltaNet (GDN): 16 key heads and 48 value heads of 128, conv width 4, conv channels
q 2048 + k 2048 + v 6144 = 10240. Untied embeddings.

## Sharding (the same as vLLM's TP2)

The shards follow vLLM's TP2, so vLLM's TP2 workers hand each rank its shard and vLLM's TP2 prefill writes matching state.

- Column-parallel (output rows split; rank r takes the r-th half in vLLM's order): attention qkv(+gate), GDN
  `in_proj_qkvz` / `in_proj_ba`, MLP `gate_up`.
- Row-parallel (input dimension K split): attention `o_proj`, GDN `out_proj`, MLP `down`.
- Per rank: attention 12 query + 2 KV heads (the KV cache holds only these); GDN 8 key + 24 value heads, conv
  channels 1024 + 1024 + 3072 = 5120 (state, replay record and vLLM's SSM / conv slots halved); MLP intermediate 8704.
- **REPLICATED** on both ranks (memory is plentiful, 275 GB per GPU): the target `lm_head` (all 248320 rows, NVFP4),
  the target embedding, and the whole draft (layers, fc, `lm_head`, embedding). So the logits, the speculative
  sampler and the draft proposal run identically on both ranks with no communication. This is deterministic by
  design: split-K is order-independent and the Philox RNG is keyed by seed and position. Both ranks therefore hold the
  same accepted count and tokens for the booking op and the GDN replay.
- The residual stream (5120) is full on both ranks: every norm, residual and quantization prologue runs on both.

## The only cross-GPU communication: the FIN boundaries

Each layer has two row-parallel ops (`o_proj` or `out_proj`, and `down`), i.e. 128 FIN ops per step. Each FIN op has
5120 outputs = 40 M-tiles of 128 rows. Each tile has one finisher instruction per rank. Its 4 epilogue warps
(128 threads, one output row per thread) hold `y[NT]` in fp32. `y` is the TMEM accumulator times alpha plus the tile's
later parts, which arrive from other SMs and are added in a fixed order. This is rank r's pre-residual partial
`y_r`. The exchange (`tp2_exchange` in `megakernel.cu`, called in `epilogue_fin`) works as follows:

1. Each thread stores its words into the peer's receive slot (`st.relaxed.sys.global.b64`).
2. It polls its own slot (`ld.relaxed.sys.global.b64`) until every word carries this launch's tag. Words that are not
   there yet are re-loaded in rounds, as in the local parts' gather.
3. It forms `y = y_0 + y_1` with rank 0's value first, then continues as on one GPU: bf16 output, residual add, sum of
   squares, the next op's B operand.

Word format `{hi32 = step_seq, lo32 = payload}`. The default payload is a bf16 pair (rows `2j` and `2j+1`). With
`-DPEAR_TP2_F32=1` it is one fp32 per word. Each rank adds its own partial rounded the same way the peer receives it.
Both ranks add the same two values in the same order, so they stay bit-identical. In bf16 mode the result is
`bf16(bf16(y_0) + bf16(y_1))`, which is what vLLM TP2 computes: its row-parallel outputs are bf16, all-reduced in
fp32.

Slots: one per FIN op instance (`[40 tiles][NT=8][128 rows]` u64, 320 KB). Slots are never shared between ops,
because the peer may be one op ahead. Within a tile the words are ordered by row, so that one warp store of word `j`
covers 256 contiguous bytes, fully coalesced on NVLink. In total there are about 41 MB of slots per rank.

### Why relaxed sys-scope stores and polls of tagged u64 words are enough

1. **Strong pair across GPUs.** Both accesses are strong `.sys`-scope operations, a scope that contains both GPUs'
   threads, so in the PTX memory model they are morally strong with respect to each other. `.gpu` scope would not be
   enough.
2. **Atomic word.** An aligned 8-byte scalar access is single-copy atomic. That is why each word is a u64 and not one
   element of a vector access. A load never returns the tag of one store with the data of another.
3. **No release / acquire, no fence.** The value travels inside the word that carries its tag, and the reader reads
   nothing else the writer wrote. A sys-scope fence would also wait for the SM's in-flight TMA weight loads. The TP2
   SASS adds 4 `STG.E.64.STRONG.SYS` and 8 `LDG.E.64.STRONG.SYS` and no MEMBAR / FENCE compared with TP1.
4. **Tags never repeat, so slots are never reset.** `step_seq` is the same on both ranks, strictly increasing per
   launch and never 0. Words from earlier launches, from a launch with fewer tokens, or from a zeroed arena can never
   match it until the u32 wraps (about 4.3e9 launches). The host must zero the arena at allocation and must never
   restart the counter while the arena's contents persist.
5. **Slot reuse at the next launch.** The peer overwrites slot `(op f, tile t)` in launch s+1 only after its launch s
   completed. That required this rank's last-FIN partials, which depend through data on this rank's reads of every
   earlier slot of launch s: each FIN op's partials depend on all 40 tiles of the previous FIN op. Even if a read
   returned the overwrite, its tag s+1 differs from s, so the poll would hang instead of producing a wrong value.
   Correctness of the values never depends on memory ordering; only liveness does.
6. **A rank one step ahead.** A rank can be at most one FIN op ahead within a launch and at most one launch ahead
   across launches, and in that launch no further than its first FIN poll. That is why every FIN op has its own slots.
7. **No deadlock within one GPU.** A tile's later parts are the first segments of other SMs' following
   instructions, and they are stored before those instructions' own finisher spins. A finisher's peer partial needs
   only the peer's local parts.
8. **Host liveness requirements.** Both ranks must run the same megakernel launches, in the same order, with the same
   `step_seq`, the same token count T and the same schedule. A launch on one rank only, including a warm-up, makes the
   other rank spin forever (there is no timeout). `PEAR_TP2_CHECK=1` compares the host inputs of every launch across
   the ranks and raises on a difference.

### Cost of an exchange

The micro-benchmark `../benchmarks/nvlink_exchange_pingpong.cu` (one tagged-u64 round between two B300s over NVLink)
measured 1.2-1.3 µs with 1 CTA, 1.6 µs with 40 CTAs x 80 KB, and 2.4 µs with 40 CTAs x 320 KB. A bf16 boundary at T=8
moves 160 KB per direction, about 1.9 µs by interpolation. With 128 boundaries that is about 0.24 ms per step. Most of
it stays on the critical path: the producer warps keep streaming the next op's weights during the poll, but the next
op's B operand cannot be built before the exchange ends.

## Peer memory (host side): PeerArena

`peer.py`: one arena per rank, allocated the way vLLM's `CustomAllreduce.create_shared_buffer` does it (`cudaMalloc`,
`cudaIpcGetMemHandle`, an all-gather of the handles over the TP group's CPU group, `cudaIpcOpenMemHandle`), so it is
mapped in both processes. `arena.local` is this rank's device address; `arena.remote` is the peer's arena, valid on
this device. The layout comes from `schedule.tp2_layout(cfg)`: a list of `(name, nbytes)`, packed in order at aligned
offsets, with offsets from `arena.offset(name)`. The arena is zeroed once before either rank's first launch (a barrier
keeps the peer from launching into it earlier).

## Header and descriptors

- The step header gets `step_seq` (u32, word `SR_STEP_SEQ` = 9 of `common/csrc/step.cuh`), set by the runner from a
  per-runner launch counter that starts at 1.
- The OpDesc of a FIN op gets `recv_local`, `recv_remote` (u64 device addresses) and `tp`.

## Per-rank shapes (compile time)

- `common/csrc/tp.cuh`: per-rank head counts as `-D` defines with TP1 defaults (`PEAR_ATT_HQ`, `PEAR_ATT_HKV`,
  `PEAR_GDN_H`, `PEAR_GDN_HV`, `PEAR_GDN_HEAD_ITEMS`, `PEAR_ATT_MAX_SPLITS`) plus `PEAR_TP`. The `static_assert`s hold
  TP1 builds to the whole model's shapes.
- `extension.py`: `BlackwellNvfp4Tp2Extension` builds the same sources with the TP2 flags into its own op namespace
  (`pear_deploy_blackwell_nvfp4_tp2`).
- GDN: 24 value heads x 6 row groups = 144 items per rank (TP1: 48 x 3), with even row boundaries.
- Attention: with 2 KV heads per rank, one split per SM would be 72 splits per head at 144 SMs, more than TP1's cap
  of 40. TP2 raises the cap to 64, the most the combine's `static_assert` allows. A rank then runs 2 x 64 = 128 split
  items on 144 SMs (see bug 2 below).
- `tp_shapes.py` mirrors the constants for the Python schedule builder.

## SM count on B300

A B300 has 148 SMs (4 x 37). The schedules need a count with more divisors, so `PEAR_NSM=144` launches 144 CTAs per
rank, and both ranks must use the same count (checked at start). The draft's attention window is capped to what 144
SMs' attention items hold (18 splits x 112 keys).

## Bugs found on hardware (patch 0005)

1. Empty `in_z` instructions waited for a B-ready tag that is never published, so the launch hung.
2. TP2 has fewer attention split items (kv_heads x n_splits = 128) than SMs (144). Combine items placed on SMs without
   a split read the gate before the qkv projection had finished, so 4 query heads per rank were wrong. Combines now go
   on SMs that run a split.
3. With vLLM's multiprocessing executor, rank 0's output copy could run before the launch that writes it.

Not fixed: a TP1 test configuration with 148 CTAs for the target and 144 for the draft deadlocks at the draft's epoch
barrier. TP2 uses 144 for both and is not affected.

## Tried without gain (not in the patches)

A part-level exchange (each SM sends its own part to the peer's finisher instead of finisher-to-finisher) and pacing
knobs for the weight stream were measured and reverted: neither made the step faster.
