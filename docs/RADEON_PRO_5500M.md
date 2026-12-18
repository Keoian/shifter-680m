# shifter on a Radeon Pro 5500M (Windows)

Machine: MacBook Pro 16 (2019) under Windows 11, Radeon Pro 5500M (`gfx1012`, RDNA1, 8 GB,
AMD driver 23.9.3, hybrid mode with the Intel iGPU driving the display), i9-9980HK, 32 GB.
Model: Qwen4-35B-A3B, `turboderp/Qwen4-35B-A3B-exl3` revision `3.17bpw_h4_ng8`.
Branch `radeon-pro-5500m`, published as this repository's `main`. Begun 2026-12-13.

**The short version** (the machine, the results, what worked, what did not and why):
[RADEON_PRO_5500M_HISTORY.md](RADEON_PRO_5500M_HISTORY.md). This file is the lab notebook behind it.

**Status (17 December).** The server on port 8081 runs this build: 393,216 tokens of context,
the KV cache with 8-bit keys and 4-bit values, four CPU threads computing experts that are not
in VRAM (their share chosen by measured round time when the CPU throttles), the delta net's
weights in 6 bits, the Q8_0 picture encoder in VRAM only while pictures come, and a chat page
at `/`. Section 1's tables are from 14-15 December; the README has the current figures. Earlier
versions of this report said more than once that nothing was left to tune; each time something
was. Section 6 lists what was tried and did not pay.

## 1. Numbers

One client for all three engines (`tools/win/bench_serve.py`): a document of the given size
plus a "summarize" instruction, 300 output tokens, temperature 0, thinking off, each request
started at 74 C GPU or cooler. Reading = prompt tokens / time to first token.

| | shifter now | shifter, first working port | PolyStrata (UD-Q3_K_XL) | llama.cpp b12974 Vulkan |
|---|---:|---:|---:|---:|
| reading, 1K | **568 tok/s** (520-593) | 248 | 146 (102-169) | 88 |
| reading, 6K | **611** (599-616) | 286 | 210 (203-238) | 58 |
| reading, 27K | **573** (568-578) | 279 | 213 (200-214) | 27.6 |
| reading, 61K | **545** (542-545) | 267 | 213 (183-219) | 17.2 |
| writing, 1K | **46.0 tok/s** (40.3-51.6) | 25.8 | 29.0 (25.4-29.6) | 12.8 |
| writing, 6K | **43.9** (43.1-47.2) | 22.4 | 24.2 (22.0-24.8) | 11.8 |
| writing, 27K | **39.9** (36.0-41.8) | 19.9 | 24.0 (21.3-24.1) | 11.2 |
| writing, 61K | **33.5** (32.8-36.4) | 18.5 | 19.5 (18.7-19.6) | 9.0 |
| time to first token, 1K / 6K | **1.9 s / 10.5 s** | 4.4 s / 22.0 s | 7.3 s / 29.1 s | 13.3 s / 115 s |
| time to first token, 27K / 61K | **44 s / 105 s** | 93 s / 230 s | 121 s / 282 s | 938 s / 3,559 s |
| six-turn coding chat, first-token times summed | **10.5 s** (4.5 + 0.85 to 1.8 a turn) | not run | 33.7 s (18.8 + 1.5 to 6.1) | not run |
| coding test (24 tasks) | 21 passed, **51.9 tok/s** per whole request (see below) | 23 passed, 32.6 | 23 passed at 29.9, then 21 passed at 27.7 | not run |
| perplexity (24 chunks of 512) | 3.610 batched, 3.609 speculative path | the same | not measured on this text | 3.535 +/- 0.100 (CPU) |
| RAM free while serving | 15.1-15.8 GB (14.2 after a long context) | 15.9-17.2 GB | 11.2-12.9 GB | 8.4-11.0 GB |
| CPU while answering | 4-22% of 16 threads (five busy while writing: four of them compute experts) | 2-3% | 10-27% | 13-36% |
| largest context | **131,072** | 81,920 | 262,144 | 16K as configured |

What the rows are, and are not:

- Every engine got the same prompts (`--fixed`), 300 output tokens, temperature 0. "shifter
  now" is capacity 131,072, chunk 2048, the settings of section 4, three requests at each
  size (median and range). PolyStrata: three requests at each size; two more of its long
  requests failed with `save rows: invalid argument`. Its coding test was run twice, hours
  apart: 23 of 24 and 21 of 24. llama.cpp: two requests at 1K and 6K with a 16K context,
  one at 27K (32K context) and one at 61K (70K context), left to choose its own offload.
- "shifter now" in the speed rows is the afternoon of 14 December 2026, from the server on port
  8081. The same three prompts a size gave 37.3 / 36.7 / 30.5 / 28.6 tok/s in writing that
  morning, before the work on the experts, and the same reading speed.
- What the CPU threads are worth, measured off, on, on, off with two prompts a size: 40.3 ->
  44.2, 41.9 -> 45.4, 36.1 -> 39.8, 30.3 -> 33.3 tok/s, 8-10% at every size.
- Two runs of the same shifter build on the same prompts differ by up to 2 tok/s in writing
  (the card's temperature, and what else the CPU is doing).
- Coding test: 23 of 24 with the same 5,573 tokens on every build up to the one that feeds
  the last 5 tokens of a prompt through the verify step; that one writes other text at a
  near tie and gets 22 (`calc` fails too). Sampled at temperature 0.7 over 96 answers each:
  86 passed before that change, 84 after, within chance (+/- 4). The two paths are equally
  close to token-by-token decoding. 21 on the current build (`queens`, `brackets`, `flatten`).
  `queens` was looked into, 80 sampled answers each: 47 passed with the small kernels' original
  rounding, 46 with the current one. It is a task the model gets right somewhat more than half
  the time, so one greedy answer says little.
- The writing medians at 27K and 61K were 33.2 and 29.2 on the build before, on other text;
  on identical text a round is 1 to 3 ms shorter now. Reading plus writing is faster.
- The chat (`tools/win/chat_turns.py`): a file of 2.7K tokens, then five turns adding 76 to
  772 tokens, 80 tokens of answer each.
- Perplexity was re-run on the tuned build: 3.6100 and 3.6092, as before.
- At temperature 0.7 writing is about 2-3 tok/s lower than greedy (more drafts rejected).
- Past the old ceiling, on the command line: 98,304 tokens read at 418 tok/s and wrote at
  21.5; 125,952 tokens read at 443 and wrote at 22.1. That test text is three documents joined together and repeats
  itself, which flatters writing (96-100% of drafts accepted).

## 2. Quant

| revision | loads | perplexity | coding test | RAM free |
|---|---|---:|---:|---:|
| 2.65bpw (2-bit experts) | no: no 2-bit expert kernel | - | - | - |
| **3.17bpw** | yes | 3.610 | 23 of 24 | about 16 GB |
| 3.65bpw (3.5-bit experts) | no: read as 3-bit, perplexity 373 | - | - | - |
| 4.17bpw (4-bit experts) | yes | 3.602 | 20 of 24 | 13.6 GB |

4.17bpw is not measurably better and was a third slower per round. The loader refuses expert
bit widths it cannot read. The losing quants were deleted.

## 3. Start

```bat
C:\git\ai\shifter-680m\run-qwen4-8081.bat
```

`run-qwen4-8081-cpu6.bat` is the same with six CPU threads on the experts instead of four (about 3%
faster writing, two more cores busy while it writes).

`http://127.0.0.1:8081/v1`, OpenAI-compatible, streaming, tool calls, pictures, model name
`qwen4-35b-a3b`, and a chat page at `http://127.0.0.1:8081/`. Loopback only unless a key is on
one line in `api-key.txt` beside the script. It runs `serve.py` with `--capacity 393216 --chunk
2048 --spec-k 4 --mtp-vocab 65536 --mmproj <the Q8_0 encoder> --image-max-tokens 2040` and
`ENGINE_GPU_DEVICE=Radeon ENGINE_CPU_EXPERTS=4 ENGINE_CPU_MAX=3 ENGINE_DENSE6=1 ENGINE_KV8=1
ENGINE_KV4V=1 ENGINE_QSA_BATCH_SOFTMAX=2`; each can be overridden from the environment.
PolyStrata is untouched: `C:\git\ai\PolyStrata\run-qwen4-35b-a3b-ud-q3_k_xl.bat`.

Build: `build-win.bat all` with `CLANGXX` set to PolyStrata's ROCm clang++ (no dependency
tracking: `all` after a header change), shaders with `sh src/shaders/build.sh build/spv`.

## 4. What changed

### Faults (the engine gave wrong answers or hung)

1. **A fence left signaled after a sparse bind** (`vk.cpp`). AMD's Windows driver then let the
   next submit's wait return at once: driver timeouts at load, silently lost uploads, a lost
   device when the KV cache grew.
2. **A race in the pool top-k** (`qwen4_qsa_topk.comp`, fast path): two buckets could win;
   runs past 2,051 tokens differed from each other.
3. **A reduction AMD's compiler drops** (`qwen4_hc_up_mix_dec`, `gemv_i8_b_tile`, `gemv_sq`,
   `gemv_sq_b`): of `for (k = l; k < n; k += LANES) s += ...; s = subgroupAdd(s)` only lane 0's
   term survived, so every generated token lost all but the first activation outlier.
4. **The top-k past 8,192 tokens** (`qwen4_qsa_topk.comp`, streaming path). Its histogram loop
   ran its last trip with part of a wave, and the "all lanes agree" case then counted 32 for
   the lanes present: up to 31 of the 512 pools were left out, their slots keeping stale
   entries, for about 12% of tokens in a 12K test. Not specific to this card. Found because
   two prefill orders gave different tokens from identical scores.

### Reading

| Change | Effect |
|---|---|
| Accumulating INT8 dot (`dotPacked4x8AccSatEXT`): AMD's compiler ran the GEMM kernels out of registers with `acc + dot` (256 VGPRs and scratch, 81 after) | dense GEMM 4.4 -> 9.3 TOPS |
| Layer-major prefill: each layer runs over a pass of 8,192 tokens with its host-memory experts copied to a VRAM stage once, not read across PCIe by every chunk | 16K prompt 401 -> 472 tok/s |
| Expert GEMM skips 16-token tiles that hold no token of the expert's tile | expert GEMM -20% |
| Sparse attention pipelined: next pool prefetched, one barrier a pool, half-floats as packed pairs in 16-byte LDS reads | sparse attention -19% |
| Delta-net recurrence pipelined: next token's inputs prefetched, one barrier a token instead of three | recurrence -31% |
| The next layer's experts cross the bus on the card's copy queue (a transfer-only DMA queue) while the current layer runs, into a second stage; layer by layer now from 64 tokens instead of three chunks | 6K 555 -> 624 tok/s, 27K 517 -> 558, 1K 515 -> 585 |
| Short prompts copy ahead only the experts a layer is missing and most likely to use (14 + 0.155 a token, by heat), and a one-chunk pass leaves the store's guests alone | 100 tokens 0.54 -> 0.51 s, 300 0.91 -> 0.78, 600 1.37 -> 1.10, 1,024 1.55 -> 1.50 |
| The last few tokens of a prompt (the server feeds them separately, after a snapshot) go through the verify step, not a 40-layer pass; no swaps with the GPU waiting after a prompt | 280-350 ms -> 100-155 ms on every request |
| A reset after a long context no longer refills guests that the next prompt evicts | the 1K prompt after a 61K one: 335 -> 399 tok/s |
| The spare VRAM is refilled with experts beside the first rounds of the answer instead of before it, the most used first | first token 0.2 s (1K) and 0.34 s (6K) sooner; reading plus 200 tokens 0.3-1% |
| n-gram rows read in parallel, small uploads batched | load 166 s -> 22 s |

### Writing

| Change | Effect |
|---|---|
| Per-expert placement by a use profile, table of addresses in the kernels | 18% -> 66-69% of expert reads from VRAM at load |
| Run-time expert cache (heat with a 300-token half-life, up to 48 swaps a step, no margin) | 6K prompt, code: 20.8 -> 31 tok/s when first added; these settings +3 tok/s at 1K over 1,000 / 24 / 1.25 |
| Guests: VRAM that only prefill uses (store, stage, the tails of the scratch regions, about 2.0 GiB) holds copies of host-memory experts while writing; giving a slot up costs nothing | writing after a 6K prompt 23 -> 30 tok/s |
| Sampler: top k by a histogram instead of sorting 248,320 logits per token, penalties by a byte map | sampling 16-20 -> 5-6 ms a round at temperature 0.7 |
| One cache tick a round (it ran before every draft too, 1.8 ms each for the same swaps); the verify step's logits buffers kept between rounds (5 MB of new pages each round) | 6K prompt, code: 46.4 -> 51.2 tok/s |
| Verify step submitted in segments: two layers at a time go to the GPU while the CPU records the next (recording 1,100 dispatches took 2.5 ms with the GPU idle) | +3% (ABBA) |
| Expert swaps on the copy queue, beside sampling, the commit and the drafts (they took 4-10 ms of every round with the GPU idle) | 6K 52.7 -> 55.0 tok/s, 27K 41.6 -> 43.8 (code) |
| Every draft's expert picks count in the cache (each draft overwrote the one before, so the draft head's experts earned a third of their heat) | server, same text: drafts 9.4 -> 7.4 ms a round, answers +1.5% (after the table in section 1) |
| The 3-bit decode in four instructions a weight (a packed 16-bit multiply into a 24-bit multiply-add, no 32-bit multiply), each lane loading both words its codes lie in, the next tile row loaded a step ahead | gate and up about -12%, down -9%, output head -9%, the experts of a reading step -2.5%; same tokens |
| The sparse attention's pool scores in a reading step as a tiled product (32 tokens x 64 pools a workgroup through shared memory) instead of a wave for every (token, pool) pair | 27K prompt: scores 2.07 -> 0.53 s, reading 47.0 -> 45.4 s; over a 65K text +0.00014 +/- 0.00046 nats a token |
| An expert picked by several tokens is read and decoded once for all of them, not once for every two | gate and up -12%, down -6% |
| A step's experts grouped with prefix sums instead of a loop over all 256 in one lane | router stage 1.9 -> 0.8 ms a round |
| **Experts that are not in VRAM computed by the CPU** (`ENGINE_CPU_EXPERTS=4`, at most `ENGINE_CPU_MAX=3` a layer, the ones the fewest tokens picked; the rest crosses the bus). The CPU makes only the integer sums, the card everything that rounds, so the output is the card's to the bit (`ENGINE_CPU_CHECK=1`: 0 of 31.9 million values differ) | +8-10% at every context size, for four busy threads while it writes |
| The fence is polled, not slept on, while writing: a thread that sleeps through each verify step wakes on a core that has dropped its clock, and sampling, drafts and commit ran 2-3 times slower | server +6% for one busy core while tokens are generated |

### Context

- One sparse KV buffer a layer where one for all layers would pass the driver's 2 GiB buffer
  limit (that limit was the 81,920 ceiling).
- The dense-attention scratch no longer grows with the capacity, so capacity 131,072 costs
  nothing at short context (same placement and tokens as 32,768).
- The KV cache grows pass by pass while a prompt is read. Reserved for the whole prompt at
  once, it took the prefill's own buffers before the first token: 126K tokens read in 403 s,
  now 284 s, same tokens (`ENGINE_KV_UP_FRONT=1` for the old way).
- VRAM follows the context. When the KV cache needs room it takes guest arenas, then the
  experts' arenas, then the prefill buffers (scratch to 1,024 tokens a chunk, the layer-major
  store and stage, scratch to 512). A reset after a long context frees the KV pages, puts
  the prefill buffers back and grows guest arenas into the free VRAM. Before this, one long
  conversation slowed every later one until a restart.

Every speed change gives the same tokens as before it (compared by output hash at 2K to 27K;
the shrink steps too). The four faults change output because it was wrong. The kernel
variants and switches are on only for AMD's own driver (`ENGINE_DOT_ACCSAT`,
`ENGINE_SKIP_IDLE_TILES`, `ENGINE_QSA_ATTN_PF`, `ENGINE_GDN_REC_PF`); layer-major prefill and
guests only on a discrete GPU without cooperative matrix (`ENGINE_PREFILL_SLOTS`,
`ENGINE_EXPERT_GUESTS`); the KV split only past the device's buffer limit (`ENGINE_KV_SPLIT`).
The 780M and 680M run what they ran before, except for the fixes of faults 2 and 4.

## 5. Where the time goes now

Prefill of 6K tokens (9.5 s): routed experts 2.6 s, sparse and dense attention 1.9 s,
delta-net input GEMM 1.2 s, recurrence 0.9 s, hyper-connections 0.9 s, the rest 2 s; the 1.5
s of expert copies run beside them. The GEMMs run at about 9.3-10.3 TOPS, some 65-70% of
what the card's ALUs could do with this instruction mix.

A writing round on prose (about 85 ms for 2.9 tokens): verify 71 ms, drafts 9.6, sampling
0.8, commit 2.2, the rest 1. In the verify, expert reads that miss VRAM cost about 2 ms per
percentage point of misses (a missed unit is 1.15 MiB over PCIe), the swaps that keep the
misses down no time of their own any more, and the dense weights about 31 ms, of which roughly half is the memory
traffic itself; the rest is in the small kernels (the low-rank mixes, the 2,048-row outputs
and the router read their weights at 25-75 GB/s where the large ones reach 115), not in
dispatch overhead. A draft is 1.1 ms of GPU work in 1.9
ms; the rest is 0.3 ms of CPU, 0.2 ms for the submission itself (the same empty, and the
same in a process with no memory allocated) and the experts it misses. In the verify step
the GPU works 58.0 of 59.8 ms.

### How far from the limits

Measured on this machine, so that "hardware limit" means something:

- **The bus moves 6.85 GB/s into VRAM**, on either copy queue, on the compute queue, or on
  all of them at once (`bench/bench_bus.cpp`, separate data that changes every time; with
  shared data two queues seem to reach 13.7, which is a cache). There is no second lane.
- **Power.** The driver's power reading is about 8 idle and about 50 both while reading and
  while writing (taken as watts; the card is rated at 50 W). Both modes are at the card's budget. The driver reports no clock speeds; shaders can read them
  (`ENGINE_SHADER_CLOCK=1`), and under dense work the clock does fall, see the experts below.
- **Follow-up turns in a chat** (`ENGINE_BUS_LOG=1`): the experts they use that are not in
  VRAM need at least this long on the bus, against what the pass takes:

  | new tokens | to bring in | bus floor | pass | floor / pass |
  |---:|---:|---:|---:|---:|
  | 71 | 2,631 MiB | 403 ms | 551 ms | 73% |
  | 124 | 3,513 MiB | 538 ms | 705 ms | 76% |
  | 238 | 4,421 MiB | 677 ms | 885 ms | 76% |
  | 396 | 5,144 MiB | 787 ms | 1,075 ms | 73% |

  The rest is bus time lost while the attention and delta-net layers run, because which
  experts come next is a guess: of the units copied ahead, two thirds are used at 71
  tokens and over 90% from 400. Fixed counts of 25 to 100 a layer were tried at every
  length; the rule is within a few percent of the best of each.
- **Writing** (6K context, code, 4 tokens a step, 71.5 ms a round). The dense weights of a
  verify step and how fast each group reads them:

  | | weights | time | rate |
  |---|---:|---:|---:|
  | delta-net input | 720 MiB | 6.6 ms | 114 GB/s |
  | attention input | 180 MiB | 1.9 ms | 99 GB/s |
  | attention output | 80 MiB | 1.0 ms | 84 GB/s |
  | delta-net output | 240 MiB | 3.4 ms | 74 GB/s |
  | hyper-connection mixes | 322 MiB | 5.1 ms | 66 GB/s |
  | output head | 242 MiB | 4.1 ms | 62 GB/s |
  | router | 40 MiB | 1.6 ms | 26 GB/s |

  If every one of them read as fast as the largest, the round would be about 7 ms (10%)
  shorter. Three rewrites (section 6) got none of it; a fourth, which only issues the loads
  that depend on nothing before the main loop, got 1.5 ms.
- **The experts** were said here to take "about what their VRAM reads and bus misses need".
  That was wrong on both counts. In VRAM they are bound by instructions, at a clock the 50 W
  set: `bench/bench_experts.cpp` reads the card's own clock counters (1,270-1,340 MHz with few
  experts in flight, 1,050-1,100 with many, of 1,444), and the kernel's instruction count
  accounts for all of the time. And the misses cost 5.8 ms of a 63 ms round, measured by
  running the missing experts in a step of their own (14.0 ms for the others alone, 19.9 ms
  together): a bus read also holds up the VRAM reads beside it.
- **Long prompts** keep the GPU busy all the time (9.2 of 9.5 s at 6K) with the bus copies
  beside it; the GEMMs reach 65-70% of what the ALUs could do with their instruction mix.

## 6. What was looked at and left

Ruled out here by mistake: **expert misses on the CPU**. This section used to say a missed
expert would take a thread 10 ms, from how long the loader needs to requantise weights. An
AVX2 kernel written for it takes 0.41 ms, 25 times less, and four threads beat the bus. An
estimate from other code is not a measurement.

Measured not to pay:

- **Prefill HC up-mix, outliers four at a time** (2026-12-15): the epilogue costs 0.6 of the 2.0 ms
  a 2,048-token chunk takes with the two outliers a token real data has (`bench_hcgemm`: 1.44 ms
  without outliers, 2.04 with 2, 3.07 with 8), but issuing four outliers' loads together was
  slower at 2 (2.08 ms) and only helped from 3 up: the cost is the per-token loop, not the
  latency. Staging the union's rows per workgroup would be the next try (about 1% of a read).
- **The HC combine with 128 or 256 threads a token**: bit-identical, no faster (1.33 / 1.35 ms
  against 1.30 for 2,048 tokens; 64 threads 2.6 ms). The 512-thread kernel already moves 145
  GB/s in isolation; the 1.19 s first booked to it at 27K included other steps between stamps.
- **Sparse attention sharing pools between neighbouring tokens**: every token on the same 512
  pools is only 14% faster in `bench_qsa` (16.7 -> 14.3 ms), pools changing 10% a token 12%:
  the kernel is bound by arithmetic and its barrier a pool, not by memory.
- **Two rows a subgroup for 8-bit projections**: 30-60% slower at every shape (it pays for
  6-bit ones, where unpacking dominates and the codes are 5x the weights).
- **Why the prefill expert GEMM runs at 5 TOPS in the engine and 7.6 alone** (`ENGINE_MOE_HIST=1`, a
  27K read): it runs a 2,048-token chunk at a time, 64 tokens an expert on average, and the
  routing is uneven: 12-13% of the experts get no token, 17-18% 1-4, 22-24% 5-16, 26-28% 17-64,
  about 20% more. The 64-token tiles are 38-40 tokens full on average and 29-33% hold 16 or
  fewer, each paying a whole tile's decode. Two ways out, both large: the few-token experts
  through the small-batch kernel (it would need an FP16-output epilogue like the GEMM's and a
  split tile list), or the experts of a whole 8,192-token pass in one GEMM (fuller tiles, but
  the activation records would take about 300 MB more VRAM from the experts). Measured for the
  first: a 64-token tile costs about 9.4 us an expert however few its tokens (decode floor;
  `build/tried/bench_moegemm.cpp` at 2-16 tokens an expert), the verify kernel 4.4-7.8 us for
  1-5 tokens and 12-16 us for 6-10 (two decode passes). Only the experts with 1-5 tokens (about
  a fifth of them) would gain: about 0.3 s of a 27K read (0.7%), with that path's rounding.
  Built after all (2026-12-15, `group_s`, `ENGINE_MOE_SMALL=0` off): the experts of 1-5 tokens
  go through the verify kernel with half outputs. Reading 724/727 -> 731.5 tok/s at 6K and
  682/685 -> 691 at 27K (the experts 11.48 -> 11.10 s), same texts; over the 65K text 1.4002
  against 1.3998, +0.00002 +/- 0.00056 nats a token position by position.
- Coding test on the live server with every change up to here (2026-12-15, `cf9e713`): 90 of
  96 sampled answers (temperature 0.7) and 23 of 24 greedy, against 86 and 22 before the day's
  changes; 49.1 and 46.5 tok/s over whole requests.
- The writing path's pool scorer on `v_dot2c_f32_f16` (a pool a lane, queries as packed halves
  in LDS: 80 v_dot2c in place of 160 multiply-adds and 10 conversions, 639 -> 491
  instructions, but 58 -> 107 VGPRs): no faster at 27K (0.431 ms a round either way: its 55
  workgroups are all resident whichever, and the kernel waits on memory), twice as slow at 65K
  (0.984 -> 1.943 ms: 128 workgroups no longer fit at once). Removed.
- **8-bit queries and keys in sparse attention while reading** (`qwen4_qsa_attn_pf` INT8Q,
  with the 8-bit cache and mode 2; `ENGINE_QSA_INT8Q=0` off): keys stay 8-bit in LDS (4 bytes
  a loader thread, one scale a cell), the lane's 32 query values are rounded to 8 bits with
  their own scale, a key's dot product is 8 `v_dot4_i32_i8`. `bench_qsa` 15.37 -> 14.84 ms
  (error against doubles rms 7.0e-4 -> 4.2e-3); engine, alternating, 27K: attention 8.04 ->
  7.83 s, reading 683/689 -> 693 tok/s; the 65K text 1.3995 against 1.4002 (-0.0003 +/- 0.0005
  nats a token). Not in the writing step's split kernel, where it was slower (2.72 -> 2.78 ms a
  round). Lesson: shared arrays sized by a select on spec constants (`I8 ? 1u : 2u`) cost this
  kernel all its 128-bit LDS reads and 64-bit writes (22.3 against 14.6 ms); size them from
  plain constants (an unused one is dropped).
- Paused (2026-12-15) at the user's request, and resumed. Next: 8-bit query x 8-bit key products in sparse attention (`v_dot4`, about 3% of a
  27K read if the 65K check allows the rounding), the CPU experts' share per layer set from
  their measured time (they swing 10-13 ms a round), `v_dot2` in the dense attention kernels,
  and a fresh profile.

### Pictures: the encoder in VRAM only while pictures come (2026-12-15)

The picture encoder (`--mmproj`, Qwen4's 27-layer ViT, Q8_0 file unpacked to FP16: 889 MB)
used to be loaded once at start. On this card that happened after the experts and the VRAM
reserve were placed, so its weights went to host memory (the log said "VRAM"; `ENGINE_ALLOC_LOG`
shows `host`), and a picture ran from there. Now (`ENGINE_VISION_ELASTIC`, on unless `=0`, for the
cards without cooperative matrices) the weights stay in a pinned host copy, and for each request
with pictures `vision_begin` evicts the guests of the layer-major prefill's store and stages and
of the scratch tails (as the read evicts them) and places the weights and the scratch for the
largest picture in those buffers (first fit, largest first: about 2.3 GB, three buffers and the
scratch tails); `vision_end` gives them back before the read that follows, which uses them next,
and the guests refill during the answer as after any read. If the KV cache has taken those
buffers, guest arenas are given up for buffers of the encoder's own and regrown afterwards.

Test server, the live settings, same pictures (printed text and shapes) and order:

| | encoder in host memory (old) | elastic |
|---|---:|---:|
| 1024x768 picture, first token | 11.45 s (11.01 again) | 4.15 s (5.49 again) |
| 1920x1080 picture, first token | 37.2 s | 10.9 s |
| VRAM lent while encoding | - | 1,042 MiB / 1,363 MiB, in 130 ms (copy included) |
| experts in VRAM at load | 1,808 (1.99 GiB) | 1,808 (1.99 GiB) |

The answers are the same word for word (and right: the text, the colours, the three shapes).
The encoder alone, `--probe-vision` with the whole card: 512x512 0.28 s, 1024x1024 1.97 s,
1920x1088 6.2 s. llama.cpp's mtmd with the same Q8_0 file (`strata-vision`): Vulkan with flash
attention off 0.48 / 3.31 s (with it on, every encode lost the device; 1080p would need a 4.3 GB
attention buffer, over this card's 2 GiB limit), CPU 8 threads 4.4 / 21.9 / 59 s, 4 threads
5.9 / 35.6 / 96 s. Against llama.cpp's CPU embeddings at 512x512: cosine 0.9991 a token on
average, the worst token 0.896 (to look into).

### Heat: the laptop without its cooling pad (2026-12-15)

40 minutes of requests back to back through the server (a 6K and a 27K document and a short
greedy question each cycle, `build/thermal.py`, temperature and CPU clock logged):

| | first request (card at 51 C) | after 5 minutes (median) |
|---|---:|---:|
| reading, 6K / 27K | 641 / 650 tok/s | 428 / 433 |
| writing, 6K / 27K | 44.1 / 46.5 tok/s | 33.3 / 30.6 (each 22-40) |
| GPU | 51 -> 98 C in the first minute | held at about 82 C |
| CPU clock | 120% of its 2.4 GHz base | 40% (33% at the least) |

The answer to the check question was the same in all 26 cycles; RAM stayed above 15.1 GB
free. Once the laptop is hot the CPU drops to about 1 GHz whenever the card works (it comes
back while the card idles), and the card itself slows: reading lost a third after about 9
minutes in this run, though not in every later run (another soak kept 661 / 515 tok/s). Hot
rounds take either about 70 or about 115 ms, in two states, whatever the engine does, with
the same tokens: the driver reports no clocks (D3DKMT gives the memory clock as 0), so the
cause is the card's own power or clock state.

**The CPU's experts by measurement when the CPU is throttled** (`ENGINE_CPU_ADAPT`, on with
the CPU experts on AMD's driver, `=0` off, `ENGINE_CPU_ADAPT_LOG=1` prints its choices). Three
experts a layer is right for a CPU at full clock (the card waits for it about 10 ms a round
even then, and still gains 8-10%), wrong at a third of it: rotated every 8 rounds on the hot
laptop, 27K, `ENGINE_ALT` (`main.cpp`): 3 a layer 83.5 ms a round, 2 74.8, 1 68.1, 0 68.4
(49 -> 62 tok/s). The best number depends on how throttled the CPU and the card each are, so
it is measured: a 20,000-step multiply chain timed once every 16 rounds against its fastest
(taken at load) gives the CPU's speed; slower than 1.8 times (released below 1.5) the
verify step compares a block of 16 rounds at the current number, one at a neighbour and one
at the current again, and takes the neighbour only if it is 3% faster than both (blocks: the
mean of the middle 8 rounds, started over at each request). Untriggered it changes nothing:
the set number, and the timing (about 50 us a second). A number of 0 leaves the CPU's threads
asleep and every expert to the card. Tokens are the same to the bit whatever it picks (the
same text in every run below; the server's drafts accepted per answer identical).
- Command line, hot, alternating on / off / off / on, 27K and 3,000 tokens: 65.1, 57.7,
  54.6, 57.6 tok/s: +9.3%.
- Server, 20 minutes each, same prompts paired by cycle, against a soak with it off:
  27K writing +22% +/- 8% (first version) and +25% +/- 7.5% (blocks per request, trimmed);
  6K +9% +/- 9.5% and -4.5% +/- 9.3%, within the noise of the two states above. The
  comparison is weakened by the card's own state differing between soaks (reading 428-436
  in the soak without, 515-661 in the last).
- With the pad on again (2026-12-15): writing 1,500 tokens from a rested laptop (gated at
  66 C), on / off / off / on: 27K 64.2, 64.2, 64.5, 65.1 tok/s; 6K 84.3, 85.1, 85.7, 85.7: no
  cost, same text. It does trigger there: the CPU's speed against its fastest (taken while the
  model loads, one core at its highest turbo) has a median of 1.83 at 27K, 1.08 at 6K; it then
  finds nothing better than 3 a layer.
- The pad does not keep the CPU fast under load that does not stop: 15 minutes of the soak
  above with the pad on, the CPU went from 111% of its base clock in the first minute to 45%
  after 5 minutes (speed ratio median 3.5), and the controller settled on 1-2 experts a layer
  (sometimes 0). Paired with the same soak with it off: writing 6K 39.6 against 34.4 tok/s,
  +16.3% +/- 2.2% (faster in 7 of 7), 27K 41.1 against 35.3, +12.7% +/- 3.2% (7 of 8); the
  same answers. `ENGINE_CPU_ADAPT_LOG=2` prints every block's speed ratio and verify time. Bigger chunks, measured 2026-12-15: 4,096 tokens needs a 2,623 MiB scratch
  buffer (over the 2 GiB limit); 3,072 reads 3.3% faster (6K 715 -> 739 tok/s, 27K 672 -> 694;
  the experts 11.5 -> 10.6 s at 27K) but writes 12% slower at 6K (72.4 -> 63.6) and 3% at 27K:
  the larger scratch takes the VRAM that holds experts while writing. The texts change with the
  chunk boundaries too. 2,048 stays. Smaller: 1,024 leaves 2,373 experts in VRAM instead of 1,808 and writes 2-3%
  faster (6K 72.3 -> 74.2, 27K 60.9 -> 62.1, same texts) but reads 8% slower (715 -> 655, 672 ->
  620): for agent turns, which read far more than they write, 2,048 stays. Over 1,200 tokens
  2,048 is the faster writer too (84.9 against 83.1 tok/s), once guests fill its scratch: the
  hit rate is 93-94% from the second 64 steps. The first window's 64.4% counts the prefill's
  own reads (staged, not served by the cache), and guest copies of 64, 128 or 256 experts a
  round did not change it.
- **The prefill expert GEMM with 128-token tiles** (16 waves sharing one decoded weight tile,
  so an expert's weights are decoded once for every 128 of its tokens instead of 64;
  `build/tried/exl3_gemm_rdna2_t2.comp`, `bench_moegemm.cpp`): the same bits but slower at every
  size (about 256 tokens an expert: gate/up 4.61 -> 5.34 ms, down 5.00 -> 6.07). The 64-token
  kernel reaches 7-7.6 TOPS alone, so repeated decoding is not what holds it back.
- **Decode/verify pool scores a pool a lane** (`qwen4_qsa_score_lane`, on for AMD's driver;
  `ENGINE_QSA_SCORE_LANE=0` takes `qwen4_qsa_score_dec`, the exact batched scorer, itself 14%
  faster at 65K than the old pool-a-workgroup one with the same bits): the tokens' query heads
  in LDS, a lane walks its pool's key, no cross-lane sums. A writing round's scores 1.12 ->
  0.45 ms at 27K, 2.33 -> 1.00 ms at 65K (linear in the context). Other summing order: over
  the 65K text through the writing path (`--ppl-verify 4`) 1.3998 against 1.4005 (-0.0005 +/-
  0.0006 nats a token); same texts at 6K and 27K.
- **Sparse attention's key products on `v_dot2_f32_f16`** (`qwen4_qsa_attn_pf` DOT2Q with mode 2,
  `ENGINE_QSA_DOT2Q=0` off): the lane's 32 query values rounded to halves once a token, a
  key's dot product 16 v_dot2 a pool and lane instead of 32 v_fma_mix. `bench_qsa` 8-bit cache
  16.5 -> 15.6 ms (error against doubles rms 6.3e-4 -> 7.0e-4); engine, alternating: attention
  of a 27K read 8.38 -> 7.94 s (662/677 -> 685 tok/s), 6K 718 -> 726 tok/s. Over the 65K text
  1.3998 against 1.4003 (-0.0003 +/- 0.0005 nats a token).
- **The prefill pool scorer on `v_dot2_f32_f16`** (`qwen4_qsa_score_tile` DOT2, `ENGINE_QSA_TILE_DOT2=0`
  off): the query and key slices stay packed halves in LDS and each pair of products is one
  instruction (1,024 v_dot2 where there were 2,048 FMAs). Scores of a 27K read 710 -> 437 ms,
  of a 65K read 3.43 -> 2.00 s (641-648 -> 654 tok/s). The instruction rounds otherwise than the
  two FMAs (texts change): over the 65K text 1.4003 against 1.4007, +0.0004 +/- 0.0004 nats a
  token position by position.
- **AMD's compiler emits `v_dot2_f32_f16`** (two half products into an f32 sum in one
  instruction) for `fma(float(a.x), float(b.x), fma(float(a.y), float(b.y), acc))` or
  `float(a.x) * float(b.x) + float(a.y) * float(b.y) + acc`, not for `dot(vec2(a), vec2(b))`
  (`build/dotprobe`).
- **The delta-net state in thread order** (`TORDER` in `gdn_rec` and `gdn_rec_s_pf`, its only readers
  and writers on this card; `ENGINE_GDN_TORDER=0` row-major): row i = part * 32 + m, column j
  of a head at float ((m / 4) * 512 + (j / 8) * 32 + part * 8 + j % 8) * 4 + m % 4, so a wave
  loads 4 rows as 512 consecutive bytes. The same values (`--check-decode` the same KL and
  argmax; same texts). `bench_gdn` 5 tokens 59.2 -> 46.7 us; in the engine a writing round's
  recurrence 2.20-2.25 -> 1.91-1.95 ms (6K writing 71.8 -> 72.3 tok/s). Snapshot files are not
  written with it (their format has no mark for the layout; the 8-bit cache turns them off too).
  A first try with only the pipelined kernel changed broke a 6K text: the decode kernel shares
  the state.
- **The delta-net state through LDS in coalesced pieces** (verify recurrence): its thread
  layout reads a column of 32 rows as 32 loads 512 bytes apart, and the state's 2 MB in and out
  take 53 us that way against 27.5 coalesced (`bench_gdn`, `build/gdnx`). Staged a quarter at
  a time the kernel went 52.8 -> 44.1 us for one token and 71.1 -> 62.9 for five, the same
  bits, but in the engine the round's delta-net core moved 2.445 -> 2.421 ms only. All four
  quarters at once (48.6 us) and 8 rows of each quarter a pass (71.2 at five tokens) were
  worse. A state layout in thread order would make the loads coalesced outright, but the
  decode kernel and the snapshot files share the layout.
- **The draft step's submission**: the 0.8 ms booked as "the rest" of a draft was its attention
  (timed under the attention code's own stamps); the round trip is 0.16 ms (`bench_submit`: 121
  us spinning for an empty one), so chaining drafts in one submission would gain under 0.5 ms a
  round.

- **Five drafts a step instead of four**, again, now that a verify step is cheaper (through the
  server, fixed prompts, alternating): 48.0 / 45.1 / 40.9 tok/s at 1K / 6K / 27K against 47.7 /
  49.8 / 41.4. Four stays.
- **Sparse attention for four tokens a workgroup**, each selected pool read once for all four
  (with the selection listed in ascending order, the same bits as the per-token kernel): 14.2 s
  of attention at 27K against 11.7. The time goes into the arithmetic for each position (a dot
  product, a sum across lanes, two exponentials, for every token and head), not into reading
  the pools; fewer workgroups with more shared memory hide it worse. Not kept.
- **The grouped sparse prefill** (keys shared by 16 tokens, `ENGINE_QSA_PREFILL=grouped`), which
  this card does not use because it gives wrong results here: it is also slower, 16.6 s of
  attention at 27K tokens against 11.6 for the exact per-token kernel. Not worth repairing.
  The exact kernel is now the largest part of a long read (about 10.5 s of 45 at 27K).
- **A hyper-connection row split over four waves** (260 rows of 8,192, one row a workgroup
  instead of one a wave): 3.03 -> 3.67 ms a round for the attention side, same text. The
  synchronisation cost more than the waves won. Also measured and left: the CPU kernel with
  its loops swapped so the sums stay in registers (no change), a cap on the CPU's rows
  besides its experts (no change), 4 experts a layer on the CPU instead of 3 (0.4% slower),
  and 6 CPU threads instead of 4 (3% faster a step, left at 4 for headroom on the laptop).
- **The order of a step's experts.** The missing ones first (so that the bus works from the
  start): gate and up 12.4 -> 14.2 ms a round. Last: 14.5. In order, spread among the others,
  is best. (`ENGINE_HOST_FIRST=1`)
- **Column sums of every expert**, which save an instruction a weight: 10% faster on experts in
  VRAM, but the 63 MiB of table push out 55 of them, and the misses cost as much.
  (`ENGINE_COLSUM=1`) Measured again 2026-12-15 with the CPU experts on: in VRAM 65.6 tok/s at 6K
  against 71.5; the table in host memory instead (no expert loses its place, 6 KB an expert over
  the bus) 72.5 at 6K but 59.0 at 27K against 60.5, where more experts cross the bus. Either way
  the texts changed (the unsigned kernel and the CPU's signed sums part in the last bits), so it
  would need its own quality check for at most 1%.
- **Waiting for the CPU between submissions** (a timeline semaphore for each wait) instead of
  inside one: 60 us a submission, 4.9 ms for the 80 of a step, nearly what the CPU saves. The
  card's command processor waits for an event instead, 5.5 us a hand-over.
- **The small kernels of the writing path** (the low-rank mixes, the 2,048-row outputs and
  the dense INT8 mat-vec they share). Three restructurings, each giving the same tokens:
  the LDS-tiled mat-vec for the mix's down projection (2.49 -> 3.68 ms a round, and not the
  same bits); four rows a subgroup, so that a subgroup reads each activation word once for
  four rows (the delta-net input 7.0 -> 9.9 ms a round, 52.1 -> 48.4 tok/s); the mix's
  outlier columns and values staged in LDS (no change). One row a subgroup, as it is, is
  the fastest of what was tried. The 2 ms a round once booked to the n-gram layer was the
  GPU waiting while the rest of the step was recorded, and went with the segmented submit.
- **Deeper drafts.** An earlier version of this report said depth 6 was no better than 4.
  That run never tested it: the engine capped the depth at 4 without saying so. With the cap
  lifted (`ENGINE_MAX_VERIFY`, up to 8 tokens a verify step; it now warns when it caps), the
  larger steps are correct (same top token as token-by-token decoding at every size, rollback
  fine, perplexity 3.616 at 6 tokens and 3.614 at 8 against 3.609 at 4), and depth 5 wrote one
  code prompt 8% faster. Over more text it does not hold up: prose through the server 28.8 /
  39.4 / 38.8 / 35.9 / 37.0 / 34.1 tok/s at depth 5 against 33.6 / 38.4 / 38.6 / 35.8 / 36.5 /
  35.5 at 4, depth 7 no better, and the coding test 41.5 against 40.4 tok/s with 22 of 24
  passed against 23. Depth 4 stays.
- **The VRAM reserve.** 128 MiB instead of 256 fits one more expert arena: +2% writing on the
  fixed prompts, taken. 64 MiB places the same arenas. (Swap count, half-life and
  margin were swept again once the swaps were free, on identical text: the defaults stand.)
- **Opting out of Windows power throttling** (`ENGINE_QOS`): no difference by itself; it is
  the sleeping thread, not the process class, that loses the clock.
- **Other settings.** Cache half-life 80 / 150 / 1,000 / 3,000 tokens against 300; 8, 24,
  64 and 96 swaps a step against 48; a profile prior of 100 tokens against 300; draft confidence thresholds stricter (0.55, 0.25, 0.40) and
  looser (0.30, 0.10, 0.15) than (0.40, 0.15, 0.25); a draft shortlist of 32,768 ids against 65,536 (slower); chunks of 512
  and 1,024 against 2,048; passes of 4, 8 and 16 chunks. The defaults are the best of each
  on the fixed prompts.
- **Fewer dispatches in the verify path.** A small dispatch with its barrier costs 1.8 us on
  this driver (`bench_dispatch`), so the 1,100 of a round are 2-4 ms, not the 16 ms first
  estimated.
- **Reading the n-gram rows ahead of the verify step.** No change: the 2 ms booked there are
  the PLE kernels, not the wait for the SSD.
- **Reordering the dense attention's dot pairs.** 8% slower.
- **A smaller layer-major store past 100K** (512 tokens a chunk, passes of 2,048, instead of
  giving the store up): 358 tok/s against 408 on the 6K prompt with the steps forced. The
  chunk-by-chunk fallback at 1,024 tokens is the faster of the two.

Arithmetic says not worth it:

- **The dense attention kernel** only covers the first 2,051 positions: about 0.2 s of any
  prompt, 0.06 s of a 1K one.
- **More GEMM tuning.** The kernels run at 9.3-10.3 TOPS, about 65-70% of what the card's
  ALUs could do with this instruction mix; the one cheap knob (tile groups) is taken. The
  rest is a rewrite of the staging for single-digit gains (the Bonsai 2 notes for this card
  found 3-7% a step).

Better guesses of the next experts (tested offline on every token's picks over 64K and 27K
tokens, share of the units copied ahead that are used, for units not in VRAM):

| | 71 tokens, 25 a layer | 124, 33 | 238, 51 | 396, 75 |
|---|---:|---:|---:|---:|
| by recent use (what the engine does) | 37-39% | 49-50% | 63-68% | 69-74% |
| by the same token's earlier picks | 40-42% | 51-56% | 64-68% | 69-74% |
| by the picks two layers earlier | 41-44% | 53-54% | 63-72% | 75-76% |

A token shares 47% of its picks with its last occurrence (17% with a random token), but
the experts that are *missing* are the rare ones. Five points at 71 tokens are 50 units, 8
ms of 551. For the 5 tokens of a verify step one guess in four would be right, so the
copies would cost more than they save.

Open, and a choice rather than tuning: **fewer bits for the dense weights.** A verify step
reads all of them, and the large ones at close to what the memory gives. Simulated at load
(codes rounded, the best clip for each row; 24 chunks, against 8 bits):

| | perplexity | nats a token |
|---|---:|---:|
| all at 7 bits | 3.627 | +0.0046 +/- 0.0037 |
| all at 6 | 3.669 | +0.0162 +/- 0.0064 |
| all at 5 | 4.920 | +0.3097 +/- 0.0410 |
| 6 for the delta net only (960 MiB) | 3.629 | +0.0053 +/- 0.0037 |
| 6 for the delta net and attention | 3.649 | +0.0107 +/- 0.0040 |
| 6 for the hyper-connection mixes only | 3.646 | +0.0099 +/- 0.0043 |
| 6 for the shared experts only | 3.595 | -0.0042 +/- 0.0034 |

Built (`ENGINE_DENSE6=1`, on in the start script), rotated first: the input quantizer already
rotates inputs (signs, then a Hadamard transform in blocks of 512), so the weights are rotated
the same way before they are rounded, which spreads a row's large weights over all of it (30 dB
signal to noise at 6 bits instead of 23). Measured on the build:

| delta net | over a 65,536-token text | 24 chunks of 512 |
|---|---:|---:|
| 6 bits as plain rows | +0.0040 +/- 0.0009 nats a token | +0.0052 +/- 0.0044 |
| 6 bits rotated (what is built) | +0.0007 +/- 0.0007 | +0.0041 +/- 0.0019 |
| 5 bits rotated | +0.0021 +/- 0.0008 | +0.0039 +/- 0.0038 |

The loss does not grow with position. Coding test with the same seeds: 84 of 96 sampled and 21
of 24 greedy against 86 and 21 with 8 bits. Speed: a verify step 51.8 -> 47.8 ms on the
command line; through the server, alternating, 45.1 / 44.5 tok/s at 1K / 6K against 44.9 /
40.1, reading 2-3% faster. 16 codes are packed into 12 bytes (`src/shaders/i6.glsl`); the
writing and single-token steps read them directly, a reading step unpacks a matrix (24 MiB).

The CPU's experts at other contexts: at most 3 a layer is also best with a cold cache (verify
step 61.3 ms; 62.5 with 5, 63.5 with 2, 69.5 without a limit) and at 27K (62.7 with 3 and
with 4, 64.3 with 2, 69.2 without the CPU).

Measured, and not worth the change:

- **Dense weights as stored in the checkpoint.** They are requantised to INT8 at load. The
  checkpoint holds them at 7 bits a weight (trellis width 112; 1.18 GiB for the text model),
  not the 3-4 bits of the experts, so keeping them as stored would free an eighth of their
  VRAM, about 170 MiB, and would need a 7-bit kernel family that does not exist. (An earlier
  version of this report assumed 3-4 bits and 0.8 GiB.)
- **The 8-bit KV cache, built** (`ENGINE_KV8=1`, on in the start script): int8 a value with a float
  scale a row (`src/shaders/kv8.glsl`). Against the FP16 cache: perplexity within noise on 24 x
  512 tokens (both paths) and over a 65K text (1.4005 against 1.4004); coding test 84 of 96 and
  22 of 24 (84, 21); snapshot restore exact (`--check-snapshot`). At 65K, writing 46.6 -> 52.1
  tok/s; a 27K read 4% slower (attention converts every row it loads). Snapshot files are not
  written with it.
- **One softmax rescale a pool in sparse attention** (`ENGINE_QSA_BATCH_SOFTMAX=1`, now on in the
  start script): attention 13.0 -> 11.8 s at 27K, the read 46.7 -> 44.8 s; over a 65K text
  +0.0005 +/- 0.0005 nats a token.
- **Sparse attention's scores over 8 lanes** (`ENGINE_QSA_BATCH_SOFTMAX=2`, on in the start
  script): lanes 8c..8c+7 take cell c of a pool, so one 3-step clustered add and four lane
  reads replace four 32-lane reductions; each product is one `v_fma_mix_f32` (the compiler had
  split them into conversions and FMAs); one `exp` gives the four weights; no rescale while the
  max stays (bit-identical to without those two). `bench_qsa`: 18.7 -> 15.9 ms (16-bit cache),
  21.7 -> 16.5 ms (8-bit) for 512 tokens at 27K. In the engine, alternating: attention 11.85 ->
  9.13 s on a 27K read (578/619 -> 658 tok/s), a writing round's attention 3.61 -> 3.01 ms; over
  the 65K text +0.0002 +/- 0.0005 nats a token against mode 1.
- **Two passes' weights in flight in the batched 8- and 6-bit projections** (`gemv_i8_b_pf`,
  `gemv_i6_b_pf`, constant AHEAD; `ENGINE_GEMV_AHEAD=0` turns it off): the loop waited for each
  pass's loads before asking for the next, 512 bytes of weights in flight a wave. `bench_hc`, 4
  tokens: 260 x 8,192 29.1 -> 18.8 us (8- and 6-bit), 2,048 x 4,096 85.4 -> 78.1 (8-bit) and
  59.4 -> 54.0 (6-bit), 1,024 x 2,048 31.0 -> 24.9 (8-bit); 8-bit projections of 9,216 and
  12,288 rows were 5% slower, so they keep the plain loop (`gemv_i8_b<T>_wide`). Same bits. In
  the engine, alternating, same text: a 27K writing round 51.7 -> 50.6 ms (HC 6.2 -> 5.8, delta
  net in 4.9 -> 4.6), 6K writing 64.4/66.1 -> 66.4/66.9 tok/s.
- **Large batched projections share their activation loads** (`ENGINE_GEMV_2ROW=0` turns both
  off; same bits): 6-bit projections of more than 4,096 rows for 3+ tokens take two rows a
  subgroup (`gemv_i6_b2`: 12,288 x 2,048 162 -> 142 us for 4 tokens, slower for 2 tokens and
  for 8-bit weights); 8-bit ones of K = 2,048 stage the codes in LDS once a workgroup of 8 rows
  (`gemv_i8_b_lds`: 9,216 x 2,048 170 -> 156 us). In the engine, alternating, same text:
  attention input 2.15 -> 1.85 ms and delta-net input 4.84 -> 4.73 ms a round; 6K writing
  68.9/69.1 -> 69.2/69.7 tok/s, 27K 58.4/58.6 -> 59.0/59.3.
- **The HC up-projection a row a lane** (`qwen4_hc_up_mix_dec_r`, 2-5 tokens; `ENGINE_HC_ROWLANE=0`
  keeps 16 lanes a row): the old kernel paid two 16-lane reductions, three branches and dependent
  outlier loads for every stream and token, 1,841 instructions a wave for 5 tokens. Now lane 4c+s
  holds row s*H+c whole, the four streams are a quad summed in the old order, and an outlier's
  weight comes from the row in registers (its column is uniform; the records are staged in LDS
  because AMD's compiler loads through buffer references in every lane even at a uniform address,
  read-only or not). `bench_hc`, 5 tokens: 34.0 -> 23.8 us with 3 outliers a token (identical
  outputs on that data; 32 outliers 38.1 -> 40.7). In the engine HC 5.97 -> 5.19 ms a round at
  6K; the outliers' sum order differs, so the text changes: writing path over 24 x 512 tokens
  3.6135 against 3.6265 (-0.0036 +/- 0.0027 nats a token).
- **Through the server, 2026-12-15 early morning** (`bench_serve.py --fixed`, 2 runs, GPU gated at
  74 C), read / write tok/s: 1K 498-549 / 44.9-59.0 (the day before 548-600 / 43.3-52.0), 6K
  640-667 / 51.2-52.4 (626-631 / 48.7-50.9), 27K 631-657 / 38.0-44.4 (606-608 / 40.4-41.7). A
  chat answer is harder to draft than the command line's continuation: 2.9-3.3 tokens a round
  against 4.0, so the server writes 51-58 tok/s at 6K where the command line writes 71. With
  `ENGINE_SERVE_TIMES=1` a warm round is 53-56 ms: drafts 6.6-7.4, verify 42.5-44.5, sampling
  0.9, commit 2.0-2.2, outside the engine loop 0.9-1.3 (the first request after a start: verify
  60.5 ms, the expert cache still cold).
- **Coding test on the live server after all of the above** (2026-12-15, capacity 262,144, 8-bit
  cache, mode 2, HC a row a lane): 86 of 96 sampled (84 before), 22 of 24 greedy (22).
- **The final build at the extremes** (2026-12-15 morning): `--check-snapshot` with the 8-bit
  cache 0 of 248,320 logits differ at 1K and 6K; a 245,760-token prompt reads at 501.9 tok/s
  (485.7 before the night's changes) and writes at 23.3 tok/s, 135 ms a round against 143
  (3.15 tokens a round this time against 3.52); RAM free at least 13.4 GB.
- **262,144 positions** (the start script's capacity now; the 8-bit cache makes it fit): a
  262,144-token text (27 distinct PolyStrata source files) scored with its whole context against
  its second half alone, 16K blocks from 131K to 262K: -0.182, -0.078, -0.039, -0.042, -0.021,
  -0.028, -0.014, -0.014 nats a token (the first half helps to the end). A 245,760-token prompt
  reads at 486 tok/s (506 s; the KV cache takes the second expert stage and the layer-major
  store) and writes at 24.6 tok/s (13.8-49% of expert reads from VRAM); RAM free at least
  13.6 GB. The decode path's attention partials were sized by capacity (17 MiB at 131K, 34 at
  262K) though decode never uses more than 17 chunks; capped at 32, writing at 6K is 66.9 tok/s
  at capacity 262,144 against 67.1 at 131,072 (it was -2.5%).
- **Sparse attention, two pools a barrier** (PAIR with mode 2; `ENGINE_QSA_PAIR=0` keeps one):
  each pool summed as mode 2 sums it, in the same order, so the same bits with half the barriers
  and a pair of pools requested a stage ahead. `bench_qsa`, 512 tokens at 27K: 8-bit cache 17.2
  -> 16.3 ms, 16-bit 16.5 -> 16.2. Engine, alternating, same text: attention 9.10 -> 8.53 s on a
  27K read (629/657 -> 666 tok/s), a writing round's attention 3.30 -> 3.18 ms.
- **Prefill HC up-mix: the outliers staged in LDS** (`SPARSE_LDS`, `ENGINE_HC_SPARSE_LDS=0` off): each
  token's first 8 outliers (union rank, value) are copied to LDS once a workgroup (4 KB, still
  two workgroups a CU), so an outlier costs a broadcast LDS read and two byte loads at 32-bit
  offsets instead of two cross-lane shuffles of lists loaded 16 at a time. Same bits.
  `bench_hcgemm`: 2,048 tokens with 2 outliers each 2.03 -> 1.84 ms (3: 2.22 -> 1.99, 8: 3.05 ->
  2.75; 32, through the old path past 8, slower). Engine, alternating, same texts: the HC mixes
  of a 27K read 4.33 -> 4.14 s (672 -> 675 tok/s).
- **The delta-net recurrence over two workgroups a head** (`gdn_rec_s_pf` JSPLIT, `gdn_norm_gate`;
  `ENGINE_GDN_SPLIT=1` keeps one): each of a head's 128 columns has its own recurrence, only the
  output norm needs all of them, so the columns go to 2 groups (64 instead of 32 on the card)
  and the norm and gate run after, with the same arithmetic. Same bits. `bench_gdn`: 5 tokens
  70.4 -> 58.9 us, 64 tokens 340 -> 281. Engine, alternating, same texts: the recurrence of a
  27K read 4.06 -> 3.56 s (665 -> 672 tok/s), of a 6K read 898 -> 788 ms (709 -> 715 tok/s), of
  a writing round 2.43-2.48 -> 2.21-2.25 ms.
- **The writing path's output head** (`exl3_gemv_b`, 248,320 rows, `bench_head`): instruction
  bound, 493 instructions a step of 32 weights x 5 tokens (decode 230, activations 90, dot
  products 80). Two waves a group instead of four at 5 tokens (`ENGINE_HEAD_WAVES5`; 4.34 ->
  3.95 ms; the K split differs, but the writing path's perplexity came out the same in all 24
  chunks and the texts did not change), and the step counter made wave-uniform so the
  activations' addresses are scalar (`UNI_KT`, `ENGINE_HEAD_UNI=0` off; 4.00 -> 3.63 ms, same
  bits). In the engine the head went 4.15 -> 3.46 ms a round at 6K, 4.35 -> 3.60 at 27K. The
  same counter change in the expert kernel was 1-4% slower (not taken).
- **Every float-to-half conversion is round-toward-zero** on AMD's compiler here
  (`v_cvt_pkrtz_f16_f32`, also for `f16vec2()` and under `precise`): the 8-bit cache's decoded
  values sit up to one half ulp low (0.02% on average, against 0.4% and more from the 8 bits).
- **An 8-bit KV cache** (as first measured): worth more at long contexts than the 27K measurement below suggests.
  At 65,536 tokens, 750 MiB of VRAM taken from the experts (about what 8 bits would free there)
  took expert reads from VRAM from 42.6% to 21.4% and writing from 46.4 to 37.9 tok/s (-18%), and
  the reading step had to halve its chunks. Being built.
- (Earlier:) **An 8-bit KV cache** would halve the 25 KiB a position. What that VRAM is worth was
  measured by taking it from the experts instead: 334 MiB less at 27K (the amount an 8-bit
  cache would free there) wrote 28.0 tok/s against 28.4 on the same three prompts, inside
  the noise. It would also allow contexts to about 230K, which PolyStrata serves today, and
  would change every attention kernel and the numbers they compute.
- **The output head without its second pass** (what INT8 rounding left of the activations):
  0.6 ms of a 71.5 ms round, and other output; in the drafts alone, nothing.
- **One softmax rescale a pool in sparse attention**: 9% of that kernel, 2% of a long
  prefill, at the price of bit-exact results. It is there as `ENGINE_QSA_BATCH_SOFTMAX=1`,
  off by default.

Ruled out by arithmetic:

- **All of a round's drafts in one submission** (the next draft's embedding gathered on the
  GPU). Only possible with greedy sampling, and the confidence cut-off would then be applied
  after the fact: about 1.2 ms saved per chained draft against 0.75 ms of drafts that would
  not have run, under 2% of a round.

- Vision is untested (`--mmproj none`).

### 16-17 December: accuracy against Unsloth, the context ceiling, 4-bit values

**WikiText-2 against Unsloth's GGUF in llama.cpp.** `wiki.test.raw`, the first 100 chunks of
512 tokens, the second half of each scored (the setup of bartowski's published tables).
llama.cpp b12974, compiled here from source for the CPU (`C:\git\ai\llama.cpp-src` is that
tag; the `llama.cpp-b12974-vulkan` folder is a downloaded release and was not run); PolyStrata's
own llama.cpp copy (`69f201a`) cannot load the file (it expects `blk.0.hc_attn_down.weight`, the
file has the newer `_down_inject` layout). `llama-tokenize` gives exactly the engine's 297,193
tokens. Both read the n-gram table inside Unsloth's UD-Q3_K_XL file (IQ4_NL).

| | perplexity |
|---|---:|
| llama.cpp, UD-Q3_K_XL | 7.1841 +/- 0.1166 |
| shifter, 8-bit keys and 4-bit values (the default since) | 7.6073 |
| shifter, 8-bit keys and values | 7.6480 |
| shifter, the cache in 16 bits, `ENGINE_DENSE6=0`, `ENGINE_MOE_SMALL=0` | 7.6085 |
| shifter, all 580 chunks (8-bit values) | 7.6187 |
| shifter without the n-gram table | 38.33 |
| bartowski's BF16 GGUF (published, llama.cpp b12969, context not stated) | 7.5358 +/- 0.1271 |

The same llama.cpp build gives 3.5427 on the 24-chunk document text where the December release
gave 3.5354, so the builds agree. Unsloth's file carries more bits where it matters: its experts
are IQ3_S (12.9B parameters), Q4_K (11.5B) and IQ4_XS (8.6B), about 4.0 bits; the dense weights
Q8_0; the output head Q6_K; 19.4 GB of weights against 15 GB. How much of the 6% is bits and how
much the engines is open (a llama.cpp run of a file with 3-bit experts, such as UD-IQ3_XXS,
would tell). Unsloth's 3-bit file beating bartowski's BF16 means files of different uploaders
differ by more than their quantization; their tables are not mixed here.

**The context ceiling** (the model is native to 1,048,576). Prompts that nearly fill each
capacity, 128 tokens written, `build/ceiling.sh` and `ceiling2.sh` (text: llama.cpp's own
sources, 576,581 tokens). As the context grows the engine gives the KV cache the chunk (1,024,
then 512), the second expert stage, the layer-major store and stage, and every expert arena; at
the end 0% of expert reads come from VRAM. The cache reservations the engine prints: 5,610 MiB
for 393,216 positions with 8-bit values (14.6 KiB a token), 4,653 MiB with 4-bit values (12.1).

| cache | capacity | result |
|---|---|---|
| 8/8 | 327,680 | 327,168 tokens read at 406 tok/s (806 s), written at 21.4 tok/s; RAM >= 13.4 GB |
| 8/8 | 360,448 | `kv slab failed: VkResult -2` partway through reading |
| 8/8 | 393,216 | `qsa rawK slab failed: VkResult -2` partway through reading |
| 8/4 | 393,216 | 392,704 tokens read at 318 tok/s (1,237 s), written at 24.3 tok/s |
| 8/4 | 425,984 | `kv slab failed: VkResult -2` partway through reading |

The engine stops cleanly; `vkdiag` was healthy after each. A picture after a near-full turn
(`build/visceil.sh`, `visceil384.sh`): 8/8 at 327,680, a 319,038-token turn (734 s) then a
1080p picture at 321,125 tokens, first token after 44 s; 8/4 at 393,216, a 385,038-token turn
(908 s) then the picture at 387,125, after 52 s; both answers right. The encoder then gets
buffers of its own (1,363 MiB, mostly host memory once VRAM is full). RAM free at least 10.9
and 10.3 GB (Chrome and VS Code closed).

**8-bit keys, 4-bit values** (`ENGINE_KV4V=1`, on in the start script since 17 December).
Both KV heads' values of a position share one 256-byte row, so a layer has 3 slices instead of
4 and the page-commit and snapshot code keep equal slices; a half-float scale for each 32 values
(q4_0's rule) in the scale array, which is reserved at full capacity (about 90 MB more than 8/8
at 327,680). `attn_prep` writes them; the four attention kernels read them through `vq8`,
`vq4`, `vq2` in `kv8.glsl`. Results against 8/8: the cache 3,102 MiB at 262,144 positions
against about 3,740; snapshot restore exact (0 of 248,320 logits); WikiText-2 7.6073 against
7.6480; the 65K text through the reading path 1.4002 against 1.3995 (+0.0004 +/- 0.0006 nats a
token), through the writing path 1.4015 against 1.4008 (+0.0006 +/- 0.0006); coding test 88 of
96 sampled and 23 of 24 greedy. Speed: reading the same at 6K and 27K; at 65K the sparse
attention's GPU time is +2% (18.1 against 17.7 s), the GPU stages sum to the same, and a
verify step is the same within noise (77.4 against 76.8 ms a round, alternating). The writing
path over the 65K text took 1,279 s against 1,334 (one run each). The finer scales are the
likely reason 4-bit values score better on WikiText: one scale for 256 values lets one large
value coarsen the rest of the row.

Lesson: two alternating runs at 65K first showed reading 9-13% slower with 4-bit values (580/556
against 638/635 tok/s); timed with `--timing`, the GPU stages were the same and the wall times
reversed (644 against 622). A long read's wall time also holds the n-gram table's SSD reads,
which depend on what the page cache kept from the run before (the ceiling runs had read much of
it); compare GPU stage times, not wall times, for such reads.

## 7. Things to know

- **Rounding that three shaders must share.** The expert kernel of section 4, the finish of the
  CPU's experts and the portable `exl3_gemv_b` give the same bits. AMD's compiler groups float
  factors as it likes: in `exl3_gemv_b` it scales columns 120-127 of every 128 as (x q1) K and
  the others as x (K q1). `exl3_scale` writes that out. For some hours a build used one order
  for all columns: perplexity was the same (-0.0003 +/- 0.0030 nats a token), but one coding
  task (`queens`, sampled) passed 34 of 80 instead of 46 (p = 0.06, or 0.16 without the seeds
  that raised the question). Nobody will know whether that was chance; the old bits are back,
  and with them the old answers, one for one. `bench_experts` has to print differences of
  exactly 0 after a change to these shaders or a new driver.
- **The card waits for the CPU inside a step** while `ENGINE_CPU_EXPERTS` is on, without a
  limit. Ctrl+C, the window's X, log-off and shutdown let the step in progress end first (the
  first two tested in the middle of writing). The engine was also killed once with `taskkill /F`
  while the card was certain to be waiting: the process was gone after 1.3 s, no driver reset,
  no hang report, the card worked at once. Putting the machine to sleep in the middle of an
  answer was not tried.
- `C:\git\ai\PolyStrata-data\models\qwen4-35b-a3b-UD-Q3_K_XL` is needed here too: the n-gram
  table is read from its second file.

- **Never create a buffer or sparse buffer above 2 GiB on this driver.** It is created
  without an error and the first write hangs the card until a cold boot. The engine refuses.
- RAM free settles about 1.5 GB lower after a long context: experts moved out of VRAM keep
  their host copies.
- Diagnostics: `SHIFTER_DUMP_STATS=1` and `SHIFTER_DUMP_ISA=<shader>` (the driver's register
  counts and instructions; give the bench programs a shader path, their default `gemm.spv`
  crashes this driver), `ENGINE_GUEST_CHECK=1` (reads every guest back and compares),
  `ENGINE_RES_DUMP=FILE` (the last token's residual after every layer), `ENGINE_FORCE_SHRINK=n`,
  `ENGINE_SERVE_TIMES=1`, `ENGINE_PLACEMENT_LOG=1`, `ENGINE_VERIFY_UPLOADS=1`,
  `build/bench_dispatch.exe`,
  `--check-decode --trace FILE`. Card health: `build/vkdiag.exe` prints `download ok equal=1`.
- Earlier tuning notes for this card: `C:\git\ai\bonsai2-work\HANDOFF.md` (Vulkan) and
  `C:\git\ai\PolyStrata\docs\RADEON_PRO_5500M.md` (HIP).
