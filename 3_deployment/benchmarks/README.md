# Benchmarks: how the page's deployment numbers were measured

📄 [Paper](https://xiyuanyang45.github.io/FlashRobo/paper/FlashRobo.pdf) &nbsp;·&nbsp; 🌐 [Project page](https://xiyuanyang45.github.io/FlashRobo/#mk) &nbsp;·&nbsp; 🤗 [FlashRobo-27B-NVFP4](https://huggingface.co/DCTR/FlashRobo-27B-NVFP4) &nbsp;·&nbsp; 🏠 [Repository](../../README.md)

All numbers below were measured on one machine with 2x NVIDIA B300 (148 SMs each, NVLink), one request at a time.
Both systems serve the same weights: [FlashRobo-27B-NVFP4](https://huggingface.co/DCTR/FlashRobo-27B-NVFP4) and the
[FlashRobo-27B-DFlash2](https://huggingface.co/DCTR/FlashRobo-27B-DFlash2) drafter (block size 8). Both use a BF16 KV
cache and tensor parallelism 2.

| System | Software | Launch |
|---|---|---|
| SGLang + DFlash (baseline) | `sglang==0.5.23` | `../sglang/serve.sh` |
| TP2 megakernel | PEAR `b8dbee6` + `../megakernel_tp2/patches`, PEAR's server environment (vLLM 0.28.0) | `../megakernel_tp2/serve.sh` |

## Workload: replay of recorded episodes

`run_replay.sh` downloads [DCTR/ours-infer-bench](https://huggingface.co/datasets/DCTR/ours-infer-bench) (revision
`171ab82`). It contains `replay.py` and 32 recorded FlashRobo-27B episodes per benchmark, with contexts up to 128k.
The script replays the episodes turn by turn:

- The history is the recorded one, so both systems see the same contexts.
- Only the current turn is generated, forced to its recorded length (`ignore_eos` + `max_tokens`), so both systems
  generate the same number of tokens.
- Sampling: T = 1.0, top-p 0.95, `reasoning_effort=xhigh`, concurrency 1.

The page's runs used the first 8 episodes of LIBERO, LIBERO-Pro and RoboDojo. Both runs were stopped during RoboLab,
so they cover 28 episodes in total: 4 RoboLab episodes, the 4th one partial in the megakernel run.

## Metrics

**End-to-end TPS (Figure 8).** `e2e_tps.py`:

$$\text{end-to-end TPS} = \frac{\sum_\text{turns} \text{generated tokens}}{\sum_\text{turns} (\text{last token time} - \text{request send time})}$$

Prefill and the time to the first token are counted. On the page, SGLang + DFlash gets 423 / 428 / 533 / 534 and the
TP2 megakernel 803 / 809 / 880 / 827 (LIBERO / LIBERO-Pro / RoboDojo / RoboLab), so the ranges are 423–534 and
803–880. The page's "1.7× faster than SGLang" is the mean of the four ratios (1.90 / 1.89 / 1.65 / 1.55).

**Decoding TPS by context length (Figure 9, "1,000+ TPS").** `ctx_table.py`, megakernel only. PEAR's deploy server
logs one line per megakernel launch. Two consecutive launches of a request give one verify step: its time and its
accepted tokens. Steps are grouped into 512-token context buckets per benchmark:

- A bucket with at least 50 steps is *measured*: tokens / time.
- The others come from a per-benchmark least-squares fit $\text{step ms} = a + b \cdot \text{context}_k$, with
  $\text{TPS} = 1000 \cdot \text{tokens per step} / \text{step ms}$.

The fit is $a \approx 3.74$ ms and $b \approx 0.0053$ ms per 1k tokens. The page's "1,010–1,154 TPS on prompts up to
16k" is the mean of the measured buckets up to 16,384 tokens, per benchmark (RoboDojo lowest, LIBERO highest). This
metric is decode speed inside the server, so prefill is not in it.

**Time per step and launch overhead (Figure 7).** Time per decoding step (draft + verify) = accepted tokens per step /
end-to-end TPS, taken at the middle of the four-benchmark range:

- SGLang: 3.91 / 478.5 = 8.17 ms. The 3.91 is the mean `accept len` of SGLang's server log.
- Megakernel: 3.88 / 841.5 = 4.61 ms. The 3.88 is tokens per launch from the launch log.

The 3.6 ms difference is the page's launch / synchronisation / host-scheduling overhead. It is not measured on its
own. Because both step times come from end-to-end speeds, they include each step's share of prefill.

**GPU kernels per SGLang step (Figure 7).** `sglang_step_profile.py` profiles 30 steps of one LIBERO-Pro request with
SGLang's `/start_profile` and counts the trace's GPU kernels. The page's trace has 39,103 kernels in 30 steps: 1,303
per step, 82.7% shorter than 10 µs, median 4.4 µs.

**Target vs draft inside one launch (3.19 ms + 0.53 ms).** Measured with globaltimer stamps that the kernel wrote at
the start of every instruction, on three consecutive launches of a replay. This instrumentation was debug-only and
is not part of the patches.

**NVLink exchange latency (DESIGN.md).** `nvlink_exchange_pingpong.cu`: one tagged-u64 exchange round between the
two GPUs, at the payload sizes of a FIN boundary.

## Caveats

- **Debug options.** The megakernel numbers were measured with `PEAR_TP2_CHECK=1` (a per-launch host-side
  cross-rank check, the default in `serve.sh`) and with a debug hang watchdog that is not part of the patches.
- **Shared turns.** The SGLang run logged 21 turns of one RoboDojo episode twice (a restarted episode). The megakernel
  run has 26 fewer RoboLab turns (its 4th episode is partial). The page averages each run over its own rows.
  `e2e_tps.py` counts every turn once and also reports the shared turns. On those, SGLang gives 542 (RoboDojo) and 539
  (RoboLab) instead of 533 and 534; the megakernel numbers do not change.
- **Request-to-turn mapping.** The context table built for the page mapped server requests to replay turns by order.
  The server log also held 4 requests of an aborted earlier start, so the dataset labels were shifted by 4 turns.
  `ctx_table.py` now matches each request by its first decode position (655 of 656 turns matched). With the
  corrected mapping, the up-to-16k means are 1,154 / 1,123 / 1,010 / 1,022 instead of 1,154 / 1,123 / 1,009 / 1,025.
  The fit changes by less than 1%.
- **Simulation only.** The page's decision timings re-time recorded episodes at these measured speeds; they are not
  live closed-loop runs.
