# shifter on a Radeon Pro 5500M (Windows)

Machine: MacBook Pro 16 (2019) under Windows 11, Radeon Pro 5500M (`gfx1012`, RDNA1, 8 GB,
AMD driver 23.9.3, hybrid mode with the Intel iGPU driving the display), i9-9980HK, 32 GB.
Model: Qwen4-35B-A3B, `turboderp/Qwen4-35B-A3B-exl3` revision `3.17bpw_h4_ng8`.
Branch `radeon-pro-5500m`, local commits only. State of 2026-12-13, late evening.

**Status: tuning is not finished.** The last settings sweep was cut short (the system ran low
on memory and the run was stopped), the 27K row and the coding test have not been re-measured
since the writing-side changes, and the items in section 6 are open.

## 1. Numbers

One client for all three engines (`tools/win/bench_serve.py`): a document of the given size
plus a "summarize" instruction, 300 output tokens, temperature 0, thinking off, each request
started at 74 C GPU or cooler. Reading = prompt tokens / time to first token.

| | shifter now | shifter, first working port | PolyStrata (UD-Q3_K_XL) | llama.cpp b12974 Vulkan |
|---|---:|---:|---:|---:|
| reading, 1K | **399-404 tok/s** | 248 | 141 | 87 |
| reading, 6K | **515** | 286 | 206 | 58 |
| reading, 61K | **466-480** | 267 | 209 | not run |
| writing, 1K | **36.6 tok/s** (32.6-36.9) | 25.8 | 28.9 (26.9-29.8) | 13.3 |
| writing, 6K | **34.7** (34.3-35.3) | 22.4 | 24.4 (23.2-25.5) | 11.6 |
| writing, 61K | 21.1-23.5 | 18.5 | 21.3 | not run |
| time to first token, 1K / 6K | **2.7 s / 12.1 s** | 4.4 s / 22.0 s | 7.6 s / 29.3 s | 13.5 s / 115 s |
| time to first token, 61K | **128-132 s** | 230 s | 294 s | not run |
| RAM free while serving | 15.8 GB (14.3 after a long context) | 15.9-17.2 GB | 8.5-12.6 GB | 8.5-11.1 GB |
| CPU while answering | 2-3% | 2-3% | 9-27% | 14-36% |
| largest context | **131,072** | 81,920 | 262,144 | 16K as configured |

What the rows are, and are not:

- "shifter now" at 1K and 6K: three requests each with the same prompts every run (`--fixed`),
  capacity 131,072, chunk 2048, the cache settings of section 4. The 61K row is two requests
  measured before the cache settings changed. PolyStrata and llama.cpp were measured once,
  earlier the same day, with a fresh tag per request, so their text differs from run to run;
  shifter's own spread between such runs is about 2 tok/s.
- Not re-measured since the changes of section 4: the 27K prompt through the server (command
  line: 498 tok/s read, 37 tok/s write on code), the coding test (23 of 24 for shifter and
  for PolyStrata, 20 of 24 for the 4.17bpw quant), and perplexity (3.610 batched, 3.609
  through the speculative path, llama.cpp 3.535 +/- 0.100 on its own quant; nothing since
  changes what a 512-token context computes).
- At temperature 0.7 writing is about 2-3 tok/s lower than greedy (more drafts rejected).
- Past the old ceiling, on the command line: 98,304 tokens read at 418 tok/s and wrote at
  21.5; 125,952 tokens read at 403 and wrote at 18.8. That test text is three documents joined
  together and repeats itself, which flatters writing (96-100% of drafts accepted).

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

`http://127.0.0.1:8081/v1`, OpenAI-compatible, streaming, tool calls, model name
`qwen4-35b-a3b`. Loopback only unless a key is on one line in `api-key.txt` beside the
script. It runs `serve.py` with `--capacity 131072 --chunk 2048 --spec-k 4 --mtp-vocab 65536
--mmproj none` and `ENGINE_GPU_DEVICE=Radeon`. PolyStrata is untouched:
`C:\git\ai\PolyStrata\run-qwen4-35b-a3b-ud-q3_k_xl.bat` (it is still the one for 262K).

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
| n-gram rows read in parallel, small uploads batched | load 166 s -> 22 s |

### Writing

| Change | Effect |
|---|---|
| Per-expert placement by a use profile, table of addresses in the kernels | 18% -> 66-69% of expert reads from VRAM at load |
| Run-time expert cache (heat with a 300-token half-life, up to 48 swaps a step) | 6K prompt, code: 20.8 -> 31 tok/s when first added |
| Guests: VRAM that only prefill uses (store, stage, the tails of the scratch regions, about 1.9 GiB) holds copies of host-memory experts while writing; giving a slot up costs nothing | writing after a 6K prompt 23 -> 30 tok/s |
| Sampler: top k by a histogram instead of sorting 248,320 logits per token, penalties by a byte map | sampling 16-20 -> 5-6 ms a round at temperature 0.7 |

### Context

- One sparse KV buffer a layer where one for all layers would pass the driver's 2 GiB buffer
  limit (that limit was the 81,920 ceiling).
- The dense-attention scratch no longer grows with the capacity, so capacity 131,072 costs
  nothing at short context (same placement and tokens as 32,768).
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

Prefill of 6K tokens (11.2 s): routed experts 2.6 s, sparse and dense attention 1.9 s,
staging the experts over PCIe 1.5 s (8.9 GiB at 6.2 GB/s, once), delta-net input GEMM 1.2 s,
recurrence 0.9 s, hyper-connections 0.9 s, the rest 2.2 s. The GEMMs run at about 9.3-9.5
TOPS, some 65% of what the card's ALUs could do with this instruction mix.

A writing round on prose (about 100 ms for 3 tokens): verify 82-90 ms, drafts 12-15, sampling
3, commit 3. In the verify, expert reads that miss VRAM cost about 2 ms per percentage point
of misses (a missed unit is 1.15 MiB over PCIe), and the dense weights about 31 ms, of which
roughly half is the memory traffic itself and half the cost of some 1,100 small dispatches.

## 6. Open

- **Settings not settled.** Half-lives under 300 tokens, more swaps a step and the draft
  confidence thresholds were being swept when the run was stopped. Draft depth 6 was no
  better than 4.
- **Re-measure**: 27K through the server, 126K after the shrink steps were reordered, the
  coding test, PolyStrata and llama.cpp with fixed prompts.
- **Dense weights as 8-bit copies.** They are requantised to INT8 at load (about 1.6 GiB of
  VRAM, read whole every round). Kept in the checkpoint's 3-4 bit form they would free about
  0.8 GiB for experts; every dense kernel on the writing path would need an EXL3 variant.
- **Fewer, larger dispatches in the verify path** (about 16 ms a round is scheduling).
- **The dense attention kernel** (first 2,051 positions only): 16 waves a workgroup holds it
  to 128 registers with scratch spills; 1.69 TFLOPS.
- **GEMM micro-tuning**: larger k-steps, fewer barriers; perhaps 10-20% of the GEMM time.
- **An 8-bit KV cache** would halve the 25 KiB a position and is what 262K would need.
- **Batched softmax in sparse attention** (one rescale a pool instead of four): about 10% of
  that kernel, at the price of bit-exactness.
- Vision is untested (`--mmproj none`).

## 7. Things to know

- **Never create a buffer or sparse buffer above 2 GiB on this driver.** It is created
  without an error and the first write hangs the card until a cold boot. The engine refuses.
- RAM free settles about 1.5 GB lower after a long context: experts moved out of VRAM keep
  their host copies.
- Diagnostics: `SHIFTER_DUMP_STATS=1` and `SHIFTER_DUMP_ISA=<shader>` (the driver's register
  counts and instructions; give the bench programs a shader path, their default `gemm.spv`
  crashes this driver), `ENGINE_GUEST_CHECK=1` (reads every guest back and compares),
  `ENGINE_RES_DUMP=FILE` (the last token's residual after every layer), `ENGINE_FORCE_SHRINK=n`,
  `ENGINE_SERVE_TIMES=1`, `ENGINE_PLACEMENT_LOG=1`, `ENGINE_VERIFY_UPLOADS=1`,
  `--check-decode --trace FILE`. Card health: `build/vkdiag.exe` prints `download ok equal=1`.
- Earlier tuning notes for this card: `C:\git\ai\bonsai2-work\HANDOFF.md` (Vulkan) and
  `C:\git\ai\PolyStrata\docs\RADEON_PRO_5500M.md` (HIP).
