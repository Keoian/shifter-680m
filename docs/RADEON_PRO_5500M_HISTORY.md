# Making Qwen4-35B-A3B fast on a 2019 MacBook Pro's Radeon Pro 5500M

What was done between 12 and 17 December 2026 to run Qwen4-35B-A3B well on an 8 GB, 50 W laptop GPU with **shifter**, a pure-Vulkan inference engine: what was measured, what worked, what didn't, and what the hardware taught along the way.

The code is in this repository. The full lab notebook with every number and every off switch is [`RADEON_PRO_5500M.md`](RADEON_PRO_5500M.md), and the open next steps are in the repository's issue #1.

---

## 1. The machine

| Part | What it is |
|---|---|
| Computer | Apple MacBook Pro 16-inch, 2019 (`MacBookPro16,1`), running Windows through Boot Camp |
| Operating system | Windows 11 Pro, version 10.0.26300 |
| CPU | Intel Core i9-9980HK: 8 cores, 16 threads, 2.4 GHz base, 16 MB L3 |
| RAM | 32 GB DDR4-2667 (2 × 16 GB, Micron) |
| GPU (used) | AMD Radeon Pro 5500M, 8 GB GDDR6: RDNA1 (gfx1012), 50 W power budget |
| GPU driver | AMD 31.0.22011.4008 (Adrenalin 23.9.3, dated 20 September 2023) |
| GPU (not used) | Intel UHD Graphics 630 |
| Storage | Apple SSD AP1024, 1 TB |
| Cooling | the laptop's own fans, normally on a cooling pad |

What the card offers to Vulkan, and what was measured on it:

| Property | Value |
|---|---|
| Card memory | 7.98 GiB, of which Windows and the desktop keep some |
| 8-bit dot products | accelerated (`v_dot4_i32_i8`, `v_dot2_f32_f16`) |
| Cooperative matrices (tensor cores) | none |
| Sparse buffers, async compute queue, transfer-only queue | yes |
| Largest safe buffer | **2 GiB**: a larger one is created without error and its first write hangs the card until a cold boot |
| Bus to card memory | **6.85 GB/s**, measured, on any queue or all at once |
| Card memory bandwidth reached by the large kernels | about 115 GB/s |
| Shader clock under load | 1,050–1,340 MHz of 1,444 (held down by the 50 W budget) |

## 2. The software

| Piece | What it is |
|---|---|
| Model | Qwen4-35B-A3B: 35B parameters, 3B active per token, 256 experts per layer, 40 layers (delta-net layers with sparse-attention layers between them), hyper-connections, a draft head (MTP) |
| Weights | turboderp's EXL3 at **3.17 bits per weight** (3-bit experts; 4-bit output head) |
| N-gram table | read from Unsloth's Q3_K_XL GGUF (the "engram" rows) |
| Expert placement profile | from PolyStrata's pack for the same model |
| Picture encoder | `mmproj-Q8_0.gguf` from PolyStrata's model folder (27-layer vision transformer) |
| Engine | shifter, Vulkan compute shaders; built with ROCm's clang++ and the Vulkan SDK's `glslc` |
| Server | `serve.py`: OpenAI-compatible API, streaming, tool calls, pictures, and a chat page at `/` |
| Start | `run-qwen4-8081.bat` |

The quant choice was measured, not assumed:

| EXL3 revision | Result |
|---|---|
| 2.65 bpw (2-bit experts) | no 2-bit expert kernel exists |
| **3.17 bpw** | **chosen**: perplexity 3.610, coding test 23 of 24 |
| 3.65 bpw (3.5-bit experts) | read as 3-bit: perplexity 373, unusable |
| 4.17 bpw (4-bit experts) | perplexity 3.602 (no measurable gain), a third slower, coding test 20 of 24 |

## 3. Where it ended up

### Through the server (what a client sees)

Fixed prompts (a document plus "summarize"), 300-token answers, greedy decoding:

| | shifter, first working port | **shifter now** | PolyStrata (same model, UD-Q3_K_XL) | llama.cpp Vulkan |
|---|---:|---:|---:|---:|
| Reading, 1K | 248 tok/s | **498–549** | 146 | 88 |
| Reading, 6K | 286 | **640–667** | 210 | 58 |
| Reading, 27K | 279 | **631–657** | 213 | 27.6 |
| Reading, 61K | 267 | **545** | 213 | 17.2 |
| Writing, 1K | 25.8 tok/s | **45–59** | 29.0 | 12.8 |
| Writing, 6K | 22.4 | **51–52** | 24.2 | 11.8 |
| Writing, 27K | 19.9 | **38–44** | 24.0 | 11.2 |
| Writing, 61K | 18.5 | **33.5** | 19.5 | 9.0 |
| Largest context | 81,920 | **393,216** | 262,144 | 16K as configured |

The server numbers are from the morning of 15 December. Reading has gained about another 5% since (half-precision and 8-bit attention products, few-token experts, the two pool-scorer rewrites).

### On the command line (latest build, continuing a document)

| Context | Reading | Writing |
|---|---:|---:|
| 6K | ~731 tok/s | ~71–72 tok/s |
| 27K | ~690 | ~57–61 |
| 65K | ~655–668 | ~46–55 |
| 245K | ~502 | ~23 |

The server writes slower than the command line (about 51–58 against 71 tok/s at 6K) because a chat answer is harder for the draft head to predict: about 2.9–3.3 tokens per round against 4.0.

### Quality

- **Perplexity** stayed within noise of the 16-bit-cache, 8-bit-weight baseline through every change: 3.610 on 24 × 512 tokens, and 1.4002 ± noise over a 65K-token text.
- **Coding test** on the live server: 90 of 96 sampled answers (temperature 0.7) and 23 of 24 greedy, up from 86 and 22 before the last day's changes; with 4-bit values in the cache (the default since 17 December) 88 of 96 and 23 of 24. The tasks, the grading and every run are in [`CODING_TEST.md`](CODING_TEST.md).
- **Pictures:** the printed text, its colours and the shapes in a test picture read back correctly at 1024×768 and 1080p.
- **Against Unsloth's GGUF in llama.cpp** (WikiText-2, the first 100 chunks of 512 tokens, identical tokens, the same n-gram table): llama.cpp b12974 with UD-Q3_K_XL scores 7.184 ± 0.117, shifter 7.607 with the live settings (4-bit values), 7.648 with 8-bit values and 7.609 with the cache in 16 bits and its approximations off. Unsloth's file has about a third more bits where it matters (experts at about 4.0 bits against 3, an output head at 6.5 bits against 4); how much of the 6% is bits and how much the engines is not yet separated. Details in the README.

### Resources

- About 12.8 GB of RAM free while serving with pictures on (13–15 GB without), leaving room for other work on the machine.
- About 13% of the CPU's 16 threads busy on average over a request: four threads compute experts and one polls the GPU while writing.

---

## 4. How the work was done

The method mattered as much as the changes:

- **Same text or a measured quality check.** Every speed change either gives the same output, checked by hashing the generated text at 2K to 27K, or passes a perplexity check: position by position over a 65K-token text, against the run without it. The rule: different rounding is fine if perplexity stays within noise. Bigger changes also got the 24-task coding test (24 greedy plus 96 sampled answers).
- **Alternating order (ABBA).** On, off, off, on: so the card's warming up doesn't masquerade as a gain.
- **Temperature gating.** Each timed run waits for the GPU to cool to 66 °C (read from Windows' own GPU performance data).
- **Engine, not bench.** A kernel faster in isolation is only kept if the engine is faster with it, on the same text. Several weren't.
- **Measure, don't estimate.** Two early "not worth it" verdicts were wrong because they rested on estimates (see section 8).
- **Look at the compiler's output.** The driver can print each shader's register count and instructions (`SHIFTER_DUMP_STATS`, `SHIFTER_DUMP_ISA`); several wins came from reading them.
- **Never above 2 GiB per buffer**, and a card health check (`vkdiag`) after any risky run.

---

## 5. Bugs fixed first (the engine gave wrong answers or hung)

1. **A fence left signaled after a sparse bind.** AMD's Windows driver then let the next submit's wait return immediately: driver timeouts at load, silently lost uploads, a lost device when the KV cache grew.
2. **A race in the pool top-k** (sparse attention's selection): two buckets could both win, so runs past 2,051 tokens differed from each other.
3. **A reduction AMD's compiler drops.** In loops of the form `for (k = lane; k < n; k += LANES) s += ...; s = subgroupAdd(s)`, only lane 0's term survived, so every generated token lost all but the first activation outlier.
4. **The top-k past 8,192 tokens** (not specific to this card): a partial wave in the histogram's last trip left up to 31 of the 512 pools out, for about 12% of tokens in a 12K test. Found because two prefill orders gave different tokens from identical scores.

---

## 6. What worked

### Reading (prompt processing)

| Change | Measured gain |
|---|---|
| Accumulating 8-bit dot instruction (`dotPacked4x8AccSatEXT`): `acc + dot` had made AMD's compiler run the matrix kernels out of registers | dense matrix kernel 4.4 → 9.3 TOPS |
| Layer-major prefill: each layer runs over a pass of 8,192 tokens with its host-memory experts copied to the card once, not read across the bus by every chunk | 16K prompt 401 → 472 tok/s |
| Expert matrix kernel skips empty 16-token tiles | expert kernel −20% |
| Sparse attention pipelined: next pool prefetched, one barrier per pool, halves as packed pairs | attention −19% |
| Delta-net recurrence pipelined: one barrier per token instead of three | recurrence −31% |
| Next layer's experts copied on the transfer-only queue while the current layer runs | 6K 555 → 624 tok/s, 27K 517 → 558, 1K 515 → 585 |
| Short prompts copy ahead only the experts most likely needed | 600 tokens 1.37 → 1.10 s |
| Last few prompt tokens through the verify step instead of a full pass | 280–350 → 100–155 ms on every request |
| Tiled pool scorer for reading | 27K scores 2.07 → 0.53 s |
| Sparse attention: scores summed over 8 lanes, one softmax rescale per pool | attention 11.85 → 9.13 s at 27K (578/619 → 658 tok/s) |
| Sparse attention: two pools per barrier | 9.10 → 8.53 s (→ 666 tok/s) |
| Half-precision query × key products (`v_dot2`) | 8.38 → 7.94 s (→ 685 tok/s); 6K 718 → 726 |
| Reading pool scorer on `v_dot2` | scores −38 to −42%; 65K read → 654 tok/s |
| Delta-net recurrence split over two workgroups per head | recurrence −12%; 27K read 665 → 672 tok/s |
| Hyper-connection outliers staged in local memory | 27K read 672 → 675 tok/s |
| Experts with 1–5 tokens through the small-batch kernel instead of 64-token tiles | 6K 724/727 → 731.5 tok/s, 27K 682/685 → 691 |
| **8-bit query × 8-bit key products in sparse attention (INT8Q)** | attention 8.04 → 7.83 s, 27K read 683/689 → 693 tok/s |
| Parallel n-gram row loading | model load 166 → 22 s |

### Writing (generating)

| Change | Measured gain |
|---|---|
| Experts placed by a usage profile, with an address table in the kernels | 18% → 66–69% of expert reads from card memory |
| Run-time expert cache (heat with a 300-token half-life, up to 48 swaps per step) | 20.8 → 31 tok/s at 6K |
| Guests: card memory only reading uses (about 2.3 GB) holds copies of host experts while writing | 23 → 30 tok/s after a 6K prompt |
| Sampler top-k by histogram instead of sorting 248,320 logits | sampling 16–20 → 5–6 ms per round |
| One cache tick per round; logit buffers reused | 46.4 → 51.2 tok/s |
| Verify step submitted in segments (the GPU starts while the CPU records the rest) | +3% |
| Expert swaps on the copy queue, beside sampling and drafts | 6K 52.7 → 55.0 tok/s, 27K 41.6 → 43.8 |
| Every draft's expert picks counted in the cache | drafts 9.4 → 7.4 ms per round |
| 3-bit decode in four instructions per weight | experts −9 to −12%, output head −9% |
| An expert picked by several tokens decoded once for all | gate/up −12%, down −6% |
| Expert grouping with prefix sums | 1.9 → 0.8 ms per round |
| **CPU computes the experts not in card memory** (4 threads, up to 3 per layer; integer sums only, so the output is bit-identical) | **+8–10%** at every context |
| GPU fence polled instead of slept on (a sleeping thread wakes on a slowed core) | server +6% |
| Delta-net weights rotated and stored in 6 bits | verify step 51.8 → 47.8 ms; quality within noise |
| **8-bit KV cache** | writing at 65K 46.6 → 52.1 tok/s (+12%); made 262K fit |
| **4-bit values in the cache** (8-bit keys, a scale for each 32 values; 17 Dec) | cache −17%; context limit 327,680 → 393,216; WikiText-2 7.648 → 7.607; the 65K text within noise through both paths |
| Two passes of weight loads in flight in the batched projections | 27K round 51.7 → 50.6 ms |
| Two-row and local-memory variants for the largest projections | −0.4 to −0.5 ms per round |
| Hyper-connection up-projection, one row per lane | −0.8 ms per round |
| Output head: 2 waves per group, uniform loop counter | 4.15–4.35 → 3.46–3.60 ms per round |
| Writing-path pool scorer: batched, then one pool per lane | 1.12 → 0.45 ms (27K), 2.33 → 1.00 ms (65K) |
| Delta-net state laid out in thread order | recurrence 2.20 → 1.93 ms per round |
| Draft-cache refresh in one call | commit 2.3 → 1.6 ms per round |
| Single-token look-ahead in the draft head | −0.2 ms per round |

### Context and memory

- **One KV buffer per layer** instead of one for all: the single buffer would have passed the 2 GiB limit, which was the old 81,920 ceiling.
- **Dense-attention scratch no longer grows with capacity**, so 262K costs nothing at short context (writing at 6K: 66.9 tok/s at 262K against 67.1 at 131K).
- **The KV cache grows pass by pass while reading:** a 126K prompt 403 → 284 s.
- **Card memory follows the context.** The KV cache takes guest arenas first, then expert arenas, then the prefill buffers; a reset gives them back. Before this, one long conversation slowed every later one until a restart.
- **262,144 tokens verified useful:** over a 262K text, every 16K block past 131K scored better with the whole context than with only its second half.
- **The ceiling, measured** (17 December). The model is native to 1M tokens; the card's 8 GB sets the limit. With 8-bit keys and values 327,680 works (read at 406 tok/s, written at 21.4) and 360,448 runs out of card memory partway through reading; with **4-bit values** (the cache 17% smaller, 12.1 KiB a token) **393,216 works** (read at 318 tok/s, written at 24.3) and 425,984 does not. By then the cache has taken the reading buffers and every expert arena on the card. A picture arriving at either ceiling is still answered correctly, in 44–52 s, its encoder in buffers of its own.

### Heat

- **Automatic CPU-share switch (`ENGINE_CPU_ADAPT`).** Under sustained load the CPU throttles to about 1 GHz, even with the cooling pad, and three CPU experts per layer then make the card wait. Every 16 rounds the engine times a tiny loop; if the CPU is more than 1.8× slower than its best, it compares neighbouring CPU-expert counts by measured round time and keeps a faster one only if it wins by 3%. Results:
  - hot laptop, command line, alternating: **+9.3%** writing;
  - no pad, 20-minute server soaks: **+22–25%** writing at 27K;
  - pad on, 15 minutes of continuous load: **+16% at 6K, +13% at 27K**;
  - rested laptop: no measurable cost.

  The text is identical either way, since the CPU experts are bit-exact.

### Pictures

- **The encoder in card memory only while pictures come (`ENGINE_VISION_ELASTIC`).** Its 889 MB stay in host memory. For a request with pictures, the engine lends it memory from the reading pass's own buffers (cleared by that pass anyway), copies the weights in (about 130 ms), encodes, and gives the memory back before the read; when those buffers are gone at very long contexts, it uses guest arenas instead.
  - **What was really wrong before:** the old mode had quietly put the encoder in host memory (its log said "VRAM").
  - **Result:** first token on a 1024×768 picture 11.45 → 4.15 s, on 1080p 37.2 → 10.9 s, same answers.
- **The encoder loads Q8_0 files** (unpacked to F16 for its kernels).
- **Pictures are scaled to fit 1080p** by default (2,040 image tokens), which bounds the memory borrowed (~1.4 GB) and the encode time (~6 s).

### Serving

- **A chat page** at `http://<host>:8081/`: streaming, picture attach/paste/drop, thinking toggle, per-reply speeds, and a stop button that halts the engine within a round.
- **One start script** with everything on (`run-qwen4-8081.bat`).

---

## 7. What didn't work (tried and left)

| Idea | What happened |
|---|---|
| 4-bit experts (4.17 bpw) | no quality gain, a third slower |
| Writing-path pool scorer on `v_dot2c` | 639 → 491 instructions, but registers 58 → 107: no faster at 27K, **2× slower** at 65K (its workgroups no longer all fit). Removed. |
| Sparse attention for 4 tokens per workgroup (shared pool reads) | 14.2 s against 11.7: the kernel is bound by arithmetic and barriers, not reads |
| "Grouped" sparse prefill (keys shared by 16 tokens) | wrong results on this card and slower (16.6 against 11.6 s) |
| Pool sharing between neighbouring tokens | at most 14% in the bench even with identical pools; not worth the change |
| 128-token expert tiles (decode each weight tile once per 128 tokens) | same bits, slower at every size |
| Column sums for every expert (saves an instruction per weight) | 10% faster in card memory, but the table pushes 55 experts out; a wash, and the text changes |
| Putting the host-memory experts first in a step | 12.4 → 14.2 ms per round (slower); spread among the others is best |
| Two rows per subgroup for 8-bit projections | 30–60% slower (only pays for 6-bit) |
| Three rewrites of the small writing kernels (local-memory tiling, 4 rows per subgroup, staged outliers) | none faster; one row per subgroup stays |
| Hyper-connection row split over 4 waves | 3.03 → 3.67 ms per round (slower) |
| 128/256-thread hyper-connection combine | bit-identical, no faster |
| Prefill outliers four at a time | slower at the 2 outliers real data has |
| Delta-net state staged through local memory | 16% faster in the bench, unchanged in the engine |
| Uniform loop counter in the expert kernel (it helped the output head) | 1–4% slower |
| Deeper drafts (5–7 tokens) | correct, but no faster over prose or code; depth 4 stays (retested after later speedups: still 4) |
| 2 CPU experts per layer, or 4 | slower than 3 (63.5 and +0.4%) |
| 6 CPU threads instead of 4 | 3% faster, but kept at 4 to leave CPU headroom for other work |
| Waiting for the CPU between submissions (timeline semaphores) | 60 µs each, nearly all of what the CPU saves; an in-stream event costs 5.5 µs |
| Chaining all drafts in one submission | under 0.5 ms per round to gain |
| Prefill chunk of 1,024 | writing +2–3%, but reading −8% |
| Prefill chunk of 3,072 | reading +3.3%, but writing −12% at 6K (its scratch takes the experts' card memory) |
| Prefill chunk of 4,096 | needs a 2.6 GB buffer: over the 2 GiB limit |
| Smaller layer-major store past 100K | slower than the chunk-by-chunk fallback |
| Guest refill rate (64/128/256 per round) | no effect |
| Cache half-life, swap counts, draft confidence thresholds, shortlist size | the defaults were best in each sweep |
| Windows power-throttling opt-out (`ENGINE_QOS`) | no difference: the sleeping thread was the problem |
| Better expert prediction (by token, by earlier layers) | at most 1–2% of a follow-up turn, offline; not built |
| Keeping dense weights at their stored 7 bits | would free only ~170 MB and need a new kernel family |
| Reordering dense attention's dot pairs | 8% slower |
| llama.cpp's Vulkan picture encoder | lost the device with flash attention on; without it, 1080p needs a 4.3 GB buffer. Our own encoder is 1.7× faster anyway. |
| Picture encoding on the CPU (8 threads) | 4.4 / 21.9 / 59 s at 512² / 1024² / 1080p: **10–16× slower** than our GPU encoder (0.28 / 1.97 / 6.2 s) |

---

## 8. What this hardware and driver taught

- **2 GiB per buffer, no more.** A larger buffer is created without error, and the first write hangs the card until a cold boot. Every large structure here (the KV cache, the scratch, the picture encoder's work memory) is split or capped to respect it.
- **AMD's shader compiler on this driver:**
  - every float-to-half conversion rounds toward zero (`v_cvt_pkrtz`), even under `precise`;
  - loads through buffer references are issued per lane even at a uniform address: stage shared data in local memory;
  - loop counters derived from the subgroup ID stay in vector registers unless broadcast;
  - `v_dot2_f32_f16` comes out for `fma(a.y, b.y, fma(a.x, b.x, acc))`, but not for `dot()`;
  - **shared arrays sized by a select on specialization constants** silently lose 128-bit local-memory access: a 50% slowdown that INT8Q's first measurement mistook for a gain;
  - `acc + dot` instead of the accumulating dot instruction ran the matrix kernels out of registers;
  - it drops some cross-lane reductions entirely (bug 3 above).
- **Fewer instructions aren't faster if registers rise.** The `v_dot2c` scorer and the dense small-kernel rewrites lost on occupancy.
- **The card is at its 50 W budget** both reading and writing. Its experts in card memory are bound by instruction count at the clock that budget allows, not by memory.
- **The bus is 6.85 GB/s** however it's driven: copying experts in is always a guess about what comes next, and follow-up chat turns run at 73–76% of that floor.
- **A thread that sleeps on the GPU fence wakes on a slowed core.** Polling it is worth 6% while writing.
- **Heat:** without the pad, the GPU hits 98–99 °C within a minute and then holds about 82 °C by cutting its own power. The CPU drops to about 1 GHz whenever the GPU works, even with the pad under sustained load. Hot writing rounds take either about 70 or about 115 ms, a card power state the driver won't report.
- **Wall time can mislead on long reads.** At 65K, two alternating runs first showed 4-bit values reading 9–13% slower; per-stage GPU timing showed the same GPU time, and the next pair reversed. A long read also waits on the n-gram table's SSD reads, which depend on what the page cache kept from the run before. Compare GPU stage times.
- **Finer scales can beat more bits.** 4-bit values with a scale for each 32 scored better on WikiText-2 (7.607) than 8-bit values with one scale for 256 (7.648): one large value coarsens the whole row.
- **Published quantization tables don't mix across uploaders.** On WikiText-2, Unsloth's 3-bit GGUF (7.184) beats bartowski's BF16 file (7.536) under the same llama.cpp version, so the files differ by more than their bits.
- **Estimates were wrong twice:**
  - CPU experts were first ruled out on an estimate of 10 ms per expert; measured, it was 0.41 ms, and the idea became the +8–10% win;
  - "depth 6 is no better" was never measured, because the engine silently capped the depth at 4.

---

## 9. Where the time goes now

- **A 6K prompt (about 9.5 s before the latest changes):**
  - routed experts 2.6 s;
  - attention 1.9 s;
  - delta-net input 1.2 s;
  - recurrence 0.9 s;
  - hyper-connections 0.9 s;
  - the rest 2 s, with expert copies running beside all of it.

  The matrix kernels reach 65–70% of what the card's arithmetic could do with their instruction mix.
- **A writing round at 6K (about 53–56 ms through the server):**
  - verify 42–45 ms: experts 15–19, dense weights, the output head 3.5;
  - drafts 6.6–7.4 ms;
  - commit 2 ms;
  - sampling 0.9 ms.

## 10. Next steps

Kept in issue #1 on the fork:
- a llama.cpp run with an Unsloth file of about our size (3-bit experts, such as UD-IQ3_XXS) on the same WikiText chunks, to split the 6% gap between bits and engines;
- finer scales for the 8-bit keys too (one per 32 values, as the 4-bit values have);
- the value scales reserved as the cache grows instead of at full capacity (about 90 MB at short context);
- the sparse attention's index keys, kept in 16 bits (about 3.4 KiB a token);
- the values kept compressed (4-bit) in attention's local memory instead of expanded to halves;
- investigating the card's two hot-state speeds;
- a fresh profile;
- adaptive draft depth;
- half-precision products in dense attention;
- more CPU expert threads when the CPU is idle;
- tuning the throttle switch's trigger;
- a server re-benchmark.
