# shifter on a Radeon Pro 5500M (Windows): final report

Machine: MacBook Pro 16 (2019) under Windows 11, Radeon Pro 5500M (`gfx1012`, RDNA1, 8 GB,
AMD driver 23.9.3, hybrid mode with the Intel iGPU driving the display), i9-9980HK, 32 GB.
Model: Qwen4-35B-A3B. Measured 2026-12-13 on branch `radeon-pro-5500m`.

**Result in one paragraph.** shifter now runs correctly on this card and reads prompts
1.6–2.4 times as fast as PolyStrata, answers sooner, and uses a fraction of the CPU and less
RAM. It does **not** write faster than PolyStrata: on prose it is 6–9% slower at 1K, 6K and
64K, 8% faster at 27K, and 9% faster per whole request on the coding test. Every request
measured took 19–47% less wall time on shifter. It serves at most about 80K tokens of context
here; PolyStrata serves 262K.

## 1. Numbers

Same client for all three (`tools/win/bench_serve.py`): one document of the given size plus a
"summarize" instruction, 300 output tokens, temperature 0, thinking off, a fresh nonce so no
prefix cache helps, each request started at 74 °C GPU or cooler. Medians of 3 requests at 1K
and 6K (2 for llama.cpp), one request at 27K and 64K. Reading = prompt tokens / time to first
token.

| | shifter (EXL3 3.17bpw) | PolyStrata (UD-Q3_K_XL) | llama.cpp b12974 Vulkan (UD-Q3_K_XL) |
|---|---:|---:|---:|
| reading, 1K | **333 tok/s** | 141 | 87 |
| reading, 6K | **385** | 206 | 58 |
| reading, 27K | **367** | 179 | not run |
| reading, 64K | **337** | 209 | not run |
| writing, 1K | 26.8 tok/s (24.1–27.4) | **28.9** (26.9–29.8) | 13.3 |
| writing, 6K | 22.9 (20.5–25.5) | **24.4** (23.2–25.5) | 11.6 |
| writing, 27K | **20.5** | 18.9 | not run |
| writing, 64K | 19.3 | **21.3** | not run |
| time to first token, 1K / 6K | **3.3 s / 16.2 s** | 7.6 s / 29.3 s | 13.5 s / 115 s |
| time to first token, 27K / 64K | **71 s / 182 s** | 145 s / 294 s | not run |
| RAM free while serving | **15.5–16.9 GB** | 8.5–12.6 GB | 8.5–11.1 GB |
| CPU while answering | **2–3%** | 9–27% | 14–36% |
| coding test (24 tasks) | 23 passed, 32.6 tok/s per whole request | 23 passed, 29.9 tok/s | not run |
| perplexity (24 chunks of 512) | 3.610 batched, 3.609 through the speculative path | not measured on this text | 3.535 ± 0.100 (CPU) |
| largest context | about 80K | 262K | 16K as configured |

Notes on the table:

- shifter: `--capacity 81920 --chunk 1024 --spec-k 4`, with the accumulating INT8 dot of
  section 4 (the last change made). Before it the same requests read 248 / 286 / 279 / 267
  tok/s and wrote 25.8 / 22.4 / 19.9 / 18.5. With the default chunk of 2048 the CLI reads a 6K
  prompt at 515 tok/s against 427 at chunk 1024, and writes slower after it.
- The coding test and the perplexities were measured before that change; it gives the same
  bits (same tokens, perplexity 3.6100 and 3.6092 again), so only the reading speed moved.
- PolyStrata's 64K row is its second attempt; the first returned
  `the engine reported an error: save rows: invalid argument`.
- llama.cpp was left to choose its own offload (`--device Vulkan1 -fa on -c 16384`); `-ngl 99`
  fails to allocate on 8 GB. Long prompts were not run on it: the context was 16K and an
  earlier project on this machine saw driver timeouts past 11.5K tokens.
- VRAM: shifter fills the card to the driver's budget less 256 MiB (6.8–6.9 of 7.2 GiB).
  PolyStrata's and llama.cpp's use was not measured.
- Writing speed depends on what is written: the speculative drafts are accepted more often in
  code. On the coding test shifter wrote 39.0 tok/s (5,573 tokens in 143 s of pure writing).
- The 27K and 64K rows are single requests, so differences of a few percent there mean little.

## 2. Quant

`turboderp/Qwen4-35B-A3B-exl3`, revision **`3.17bpw_h4_ng8`** (3-bit experts, 4-bit head).

| revision | loads | perplexity | coding test | writing (6K prompt, code, CLI) | RAM free |
|---|---|---:|---:|---:|---:|
| 2.65bpw (2-bit experts) | no: no 2-bit expert kernel | – | – | – | – |
| **3.17bpw** | yes | 3.610 | 23 of 24 | 41.4 tok/s, 93 ms a round | about 17 GB |
| 3.65bpw (3.5-bit experts) | no: read as 3-bit, perplexity 373 | – | – | – | – |
| 4.17bpw (4-bit experts) | yes | 3.602 | 20 of 24 | 30.8 tok/s, 141 ms a round | 13.6 GB |

4.17bpw is not measurably better and costs a third of the speed, 3–4 GB of RAM and almost all
of Windows' commit headroom (26.9 of 33.9 GB committed). The loader now refuses expert bit
widths it cannot read. The three losing quants were deleted.

## 3. Start

```bat
C:\git\ai\shifter-680m\run-qwen4-8081.bat
```

It serves `http://127.0.0.1:8081/v1` (OpenAI-compatible, streaming, tool calls). Without an
API key it listens on loopback only; put a key on one line in `api-key.txt` beside the script
to serve the LAN. The script runs:

```
.venv\Scripts\python.exe serve.py --model C:\git\ai\shifter-data\models\qwen4-exl3-3.17bpw ^
  --engram C:\git\ai\PolyStrata-data\models\qwen4-35b-a3b-UD-Q3_K_XL\Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf ^
  --expert-profile C:\git\ai\PolyStrata-data\packs\qwen4-35b-a3b-ud-q3_k_xl\expert-profile.txt ^
  --capacity 81920 --chunk 1024 --spec-k 4 --mtp-vocab 65536 --mmproj none --host 127.0.0.1 --port 8081
```

with `ENGINE_GPU_DEVICE=Radeon`. To go back to PolyStrata, stop this server and run
`C:\git\ai\PolyStrata\run-qwen4-35b-a3b-ud-q3_k_xl.bat`; nothing of PolyStrata was changed.

Build (clang with the MSVC ABI, Vulkan SDK; `all` after any header change):

```bat
set CLANGXX=C:\git\ai\PolyStrata\.rocm-win\Lib\site-packages\_rocm_sdk_devel\lib\llvm\bin\clang++.exe
build-win.bat all
sh src/shaders/build.sh build/spv
```

## 4. What was wrong, and what changed

Three faults, each found after the model already "ran", and one slow spot found afterwards. llama.cpp on the same tokens was the
referee for which of the engine's paths was right.

1. **A fence left signaled** (`src/vk.cpp`, `bind_sparse_slices`). After a sparse bind the
   fence stayed signaled; AMD's Windows driver then lets the next submit's wait return at once
   (Mesa clears it at submit). The engine reset a command buffer that was still running and
   refilled the staging buffer under a pending copy. Seen as a 3.8 s driver timeout at load on
   the compute-only queue (`LiveKernelEvent 141`, `VK_ERROR_DEVICE_LOST`, AMD's bug-report
   pop-up), silently lost uploads on the graphics queue (garbage logits, drafts never
   accepted), and a lost device whenever the KV cache grew past 4,096 tokens.
2. **A data race in the pool top-k** (`qwen4_qsa_topk.comp`). `select_bucket` read the shared
   `sRem` in the phase where the winning thread rewrites it, so two buckets could win. Past
   2,051 tokens two identical runs differed (KL up to 5e-2). Not specific to this driver.
3. **A reduction AMD's compiler drops** (`qwen4_hc_up_mix_dec.comp`, `gemv_i8_b_tile.comp`,
   `gemv_sq.comp`, `gemv_sq_b.comp`). Of
   `for (k = l; k < n; k += LANES) sparse += ...; sparse = subgroupAdd(sparse);` only lane 0's
   term survived, so every activation outlier but the first was lost in each decode and verify
   step. Recomputing the kernel in NumPy from dumped inputs matched "first outlier only" to
   4e-8. Perplexity over two chunks through the speculative path went from 7.21 / 6.76 to
   5.62 / 5.45 (batched 5.66 / 5.46). `gemv_shi4*`, `dspark_fold_argmax` and the Inkling
   shaders still have the loop form; Qwen4 EXL3 does not use them.

4. **An INT8 dot that costs AMD's compiler its registers** (`common.glsl`, 13 kernels). This
   one is speed, not correctness. `acc += dotPacked4x8EXT(a, b)` becomes a `v_dot4_i32_i8`
   and a separate add, and in the GEMM kernels (32 accumulators a lane) the compiler then
   used all 256 vector registers and spilled to scratch memory. Written as
   `dotPacked4x8AccSatEXT(a, b, acc)` the same kernel takes 81 registers, no scratch, and the
   inner loop is 717 instructions instead of 996. Dense INT8 GEMM: 4.4 -> 9.3 TOPS, exact
   (ABBA, 69-70 C). Reading a 6K prompt on the CLI: 358 -> 515 tok/s at chunk 2048, 305 ->
   427 at chunk 1024; writing unchanged. Found by dumping the driver's own statistics and
   instructions (`SHIFTER_DUMP_STATS=1`, `SHIFTER_DUMP_ISA=<shader name>`; pass the bench
   programs a shader, their default `gemm.spv` crashes this driver), on a lead from the
   Bonsai 2 notes for this card (`C:\git\ai\bonsai2-work\HANDOFF.md`). The saturating form
   gives the same sums while an accumulator stays under 2^31 (127 x 127 x K). It is behind
   spec constant 31 (`DOT_ACCSAT`), set on every pipeline when the driver is AMD's own;
   `ENGINE_DOT_ACCSAT=0/1` overrides. Mesa still compiles the old expression.

Other changes:

| Change | Where |
|---|---|
| Windows build, POSIX shim (mmap, pread, open with 64-bit sizes) | `build-win.bat`, `compat/win/*` |
| GPU by name (`ENGINE_GPU_DEVICE`), pipeline cache under `%LOCALAPPDATA%` | `src/vk.cpp` |
| Per-expert placement: each (layer, expert) in VRAM or host memory, found through a table of addresses (stride marker `0xFFFFFFFF`) | `src/qwen4.cpp`, `exl3_common.glsl`, `exl3_gemv.comp`, `exl3_gemv_b.comp`, `exl3_gemm_rdna2.comp` |
| Run-time expert cache: the router's picks are logged each step, and a unit read from host memory that is used more than the least used VRAM unit trades places with it (up to 24 swaps a step, 256 after a prefill chunk) | `src/qwen4.cpp` |
| VRAM given back from the least used experts when the KV cache grows | `src/qwen4.cpp`, `src/vk.cpp` |
| Parallel n-gram table reads (overlapped handles) | `compat/win/win_compat.cpp` |
| Mapped model files dropped from the working set after load | `compat/win/win_compat.cpp` |
| Small per-expert pieces uploaded once per tensor | `src/qwen4.cpp` |
| Buffers and sparse buffers above the driver's 2 GiB limit refused; new allocations zeroed on Windows; commit check before large allocations | `src/vk.cpp` |
| Default prefill chunk 2048 on discrete GPUs (4096 needs a 2.5 GiB buffer) | `src/qwen4.cpp` |
| Per-token sparse attention in long-prompt prefill on Windows (`ENGINE_QSA_PREFILL`) | `src/qwen4.cpp` |
| `--ids @FILE`, `--expert-profile`, `--ppl-verify T`, per-round timing | `src/main.cpp` |
| `serve.py`: Windows memory query, `--api-key`, `--chunk`, `--expert-profile` | `serve.py` |

Effect of the main ones, measured:

| | before | after |
|---|---:|---:|
| load | 166 s | 22 s |
| n-gram rows, one token, not in the file cache | 7.9–11.4 ms | 1.2–1.5 ms |
| n-gram rows, 4,096 tokens, not in the file cache | 33–37 s | 2.3–3.0 s |
| expert reads served from VRAM | 18% (whole tensors, in layer order) | 66–69% at load, about 80–90% once the cache has followed the conversation |
| writing after a 6K prompt, code, CLI | 20.8 tok/s (cache off) | 30.6–41.4 tok/s |
| RAM free while serving | 1.7 GB | about 17 GB |

The 780M and 680M paths are unchanged in behaviour: the placement and cache are on only for a
discrete GPU without cooperative matrix (`ENGINE_EXPERT_TABLE`), the kernels keep the
contiguous layout unless given the marker stride, and the shader fixes are the same arithmetic.

## 5. Where the time goes now

A speculative round on code after a 6K prompt (CLI, chunk 1024): 93 ms for 3.9 tokens =
verify 74 ms + drafts, cache swaps and the rest 17 ms + commit 2 ms. Inside the verify, the
routed experts take about 36 ms and everything else about 35 ms. Host memory is read over
PCIe at about 7 GB/s against roughly 160 GB/s for VRAM, and only 3.0–3.5 of the 11.5 GiB of
experts fit in VRAM, so the expert share is set by how many reads miss. Through the server on
prose a round is 120–127 ms: verify 86–100, drafts 14–19, sampling and commit 7–9.

## 6. What failed or is limited

- **Writing speed is not ahead of PolyStrata** (section 1).
- **Context is limited to about 80K tokens.** The KV cache is one sparse buffer and the driver
  allows 2 GiB; at 81,920 positions it is 2,035 MiB. A sparse buffer above the limit is created
  without an error, and the first write into it hung the card until a cold boot
  (Win+Ctrl+Shift+B did not help; `pnputil /restart-device` left the device in
  `CM_PROB_FAILED_POST_START`). The engine now refuses it.
- **A long prefill empties the cache's advantage for a while.** After the 64K prompt only
  39–62% of expert reads came from VRAM during the answer.
- **Attention is the kernel left to retune.** After the INT8 dot change it is the largest
  single phase of a 6K prefill (2.4 of 11.6 s; the routed experts 4.1 s, the delta-net
  recurrence 1.3 s) and its share grows with context. `attn_fa_rdna2` runs at 1.69 TFLOPS
  (the 680M: 2.20). Its workgroup is 16 waves that must sit on one compute unit, so the
  compiler holds each to 128 registers and spills (240 bytes of scratch, 73 scratch loads in
  the loop); it loads Q as 256 separate 16-bit reads a step and spends 1,024 of 3,695 loop
  instructions packing half-float pairs. One thing tried: adding each pair in memory order
  removes half the packs and is 8% slower (351 against 325 ms, ABBA), so it is not bound by
  instruction count. A workgroup of 4 or 8 waves is the next thing to try; the Bonsai 2
  notes report 3.1 TFLOPS on this card from one of 4 waves with a quantized cache.
- **The single-token and verify kernels were left alone.** They use 75-112 registers, no
  scratch, and read weights at about 75-115 GB/s of the card's 192; the routed experts' time
  is misses over PCIe, not arithmetic. No wave64 or tile-size work was done.
- **Vision was not tested** (`--mmproj none`).
- **Not tried:** importing the cold experts straight from the file mapping
  (`VK_EXT_external_memory_host`), which would remove 8 GiB of commit and the copy at load;
  freeing the prefill scratch for experts while writing; more than 5 tokens per verify.
- **Diagnostics kept:** `ENGINE_SUBMIT_LOG`, `ENGINE_ALLOC_LOG`, `ENGINE_VERIFY_UPLOADS`,
  `ENGINE_SERIALIZE`, `ENGINE_PLACEMENT_LOG`, `ENGINE_SERVE_TIMES`, `SHIFTER_DUMP_STATS`,
  `SHIFTER_DUMP_ISA`, `ENGINE_CHECK_DECODE_K`,
  `ENGINE_CHECK_FRESH`, `--check-decode --trace FILE` (difference per layer),
  `tools/win/vkreplay.cpp`, `vramwalk.cpp`, `memwatch.ps1`, `gputemp.ps1`, `bench_serve.py`,
  `code_eval.py`.
