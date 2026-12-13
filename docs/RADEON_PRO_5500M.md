# shifter on a Radeon Pro 5500M (Windows) — working report

> [!WARNING]
> **Not finished.** This is the state on 2026-12-13 at 01:50. The speed table, shifter's
> perplexity, the quant choice and the start command are still open, because the Radeon has
> been unusable since 01:04 (section 4) and needs a driver restart or a reboot. Everything
> marked *not run* below was written and built but has not executed on the card.

Machine: MacBook Pro 16 (2019) under Windows 11, Radeon Pro 5500M (`gfx1012`, RDNA1, 8 GB,
AMD driver 23.9.3), i9-9980HK, 32 GB. Model: Qwen4-35B-A3B, EXL3 3.17 bpw
(`turboderp/Qwen4-35B-A3B-exl3`, revision `3.17bpw_h4_ng8`) with the IQ4_NL n-gram table.

## 1. What this branch adds to shifter-680m

| Change | Files | State |
|---|---|---|
| Windows build with clang (MSVC ABI) and the Vulkan SDK | `build-win.bat`, `compat/win/*` | works |
| Pick the GPU by name (`ENGINE_GPU_DEVICE=Radeon`; the Intel iGPU is listed first) | `src/vk.cpp` | works |
| Pipeline cache under `%LOCALAPPDATA%` when `HOME` is not set | `src/vk.cpp` | works |
| `--ids @FILE` for long prompts | `src/main.cpp` | built |
| Per-expert placement for discrete GPUs (section 3) | `src/qwen4.cpp`, `src/model.*`, `src/vk.*`, three shaders | *not run* |
| VRAM given back from the least used experts when the KV cache grows | same | *not run* |
| Parallel n-gram row reads (overlapped handles) | `compat/win/win_compat.cpp` | measured without the GPU (section 2) |
| Refusal to allocate when Windows commit is short (section 4) | `src/vk.cpp` | built |
| `serve.py` on Windows (memory query, `engine.exe`, `--expert-profile`) | `serve.py` | *not run* |
| GPU temperature reader and a benchmark client for any OpenAI-compatible server | `tools/win/*` | client *not run* |

The 780M and 680M paths are unchanged: the placement is on only for a discrete GPU without
cooperative matrix (or `ENGINE_EXPERT_TABLE=1`), and the three expert kernels take the old
contiguous layout unless the stride they are given is the marker `0xFFFFFFFF`.

### Build

```bat
set CLANGXX=C:\git\ai\PolyStrata\.rocm-win\Lib\site-packages\_rocm_sdk_devel\lib\llvm\bin\clang++.exe
build-win.bat all
rem shaders (Git Bash, glslc from the Vulkan SDK on PATH):
sh src/shaders/build.sh build/spv
```

`build-win.bat` has no dependency tracking: pass `all` after changing a header.

## 2. What was measured before the card hung

All on the upstream (680M) code path, one run each, not temperature-gated.

| Test | Result |
|---|---|
| Shaders | all 113 compile; every pipeline the Qwen4 path needs is created by the AMD driver |
| `bench_gemm_vk gemm_i8_rdna2` | 4.32–4.44 TOPS, exact |
| `bench_fa attn_fa_rdna2` | 8K prefill, one layer: 324.9 ms (1.69 TFLOPS useful; the 680M: 2.20) |
| Load | 166 s (about 30,000 small uploads, one GPU submit each) |
| Writing, no speculation, 3-token prompt | **11.0 tok/s**, 86–90 ms a token |

Where a written token's 86 ms went: routed experts 48 ms (`moe.gateup` 32, `moe.down` 16),
n-gram rows 14 ms, dense layers and head 24 ms.

Why the experts are slow: the model is 13.4 GiB of weights and the card has 7.2 GiB of VRAM
budget. Upstream fills VRAM with the dense weights (1.96 GiB) and the working buffers, then
with whole expert tensors in layer order: 2.0 of 11.4 GiB of experts landed in VRAM. A token
reads about 356 MB of expert weights, 82% of it from system RAM across PCIe, in about 40 ms:
**about 7 GB/s**, against roughly 160 GB/s for VRAM.

Reference perplexity (llama.cpp b12974, CPU, UD-Q3_K_XL, 24 chunks of 512 tokens of
`shifter-data/bench/ppl-text.txt`): **3.5354 ± 0.100**. shifter's own number is not measured yet.

### n-gram table reads (measured without the GPU)

The table is read row by row from the 11.5 GB file (16 rows of 72 bytes a token) by a pool
of 15 threads. Through a plain C runtime handle Windows runs those reads one after another;
`compat/win` now opens read-only files overlapped, so they run side by side. Same rows, same
values (checksums equal); rows not in the file cache, two runs each:

| | serial handle | overlapped handle |
|---|---:|---:|
| one token (the writing path) | 7.9–11.4 ms | 1.2–1.5 ms |
| 4,096 tokens (one reading chunk) | 33–37 s (110–123 tok/s) | 2.3–3.0 s (1,380–1,810 tok/s) |

With the serial handle a first read of new text could not have passed about 120 tok/s
whatever the GPU did. Rows already in the file cache: 0.14 ms a token and 14,000 tok/s.
`SHIFTER_SYNC_IO=1` restores the serial handle for comparison.

## 3. Placement for a discrete card (written, not run)

- The dense weights, the KV cache and the working buffers stay in VRAM.
- Each routed expert (gate, up, down of one layer: 1.15 MiB at 3 bpw) is placed on its own.
  `--expert-profile FILE` ("layer expert count" lines; PolyStrata's `expert-profile.txt` has
  this format) ranks them; the most used fill the VRAM that is left, less a reserve
  (`ENGINE_VRAM_RESERVE_MIB`, default 256), in arenas of 128 MiB. The rest goes to host memory.
- The kernels find an expert through a table of addresses, one row per (tensor, expert).
- When a longer context commits more KV slabs, the least used VRAM arena is copied to host
  memory and freed.

Expected from PolyStrata's profile (13.5 M recorded picks): the hottest 25% of experts
(2.9 GiB) take 66% of the reads, 30% take 73%, 40% take 82%.

## 4. The Windows commit hang

Windows charges GPU memory to the commit limit: VRAM as well as shared memory. The limit
here was 37.7 GB (32 GB RAM and a 5.9 GB page file) and the engine takes about 16.5 GB.

- 00:47, second model run, Chrome open (commit before the run about 21 GB): the System log
  records "Virtual Memory Minimum Too Low". The run itself finished.
- From 01:04 every GPU submit on the Radeon ends in a timeout (`LiveKernelEvent 141` in the
  Application log, one per attempt): Vulkan returns `VK_ERROR_DEVICE_LOST`, at times
  `vkQueueBindSparse` returns `VK_ERROR_INITIALIZATION_FAILED`, and ROCm reports "unspecified
  launch failure". A 1 MiB buffer copy fails the same way, in every process, on either queue
  family. The card idles at 70 °C; no engine process is left; its VRAM is free.
- Closing Chrome (commit down to 15.4 GB) did not bring it back. It needs a driver restart or a reboot.

That the commit shortage caused the hang is an inference from the order of events; it was
not reproduced.

`Gpu::make` now refuses an allocation of 64 MiB or more when less than that plus 1.5 GiB of
commit is left, and says so, instead of handing the request to the driver.

For daily use the engine needs about 16.5 GB of commit beside everything else. With Chrome
and an Android emulator open this machine sat at about 21 GB, so the page file has to be
able to hold the difference at once: a fixed page file of 16 GB or more (it needs an admin
shell and the disk space) is the dependable fix.

## 5. Still to do

1. Restart the Radeon's driver, then run the placement and compare with section 2.
2. `--check-decode`, `--check-verify`, perplexity against section 2's reference.
3. Speculative decoding (`--spec-k`), prefill speed, `serve.py`, the table against PolyStrata
   (chat 24–26 tok/s, reading 262–278 tok/s at 6K) and llama.cpp at 1K, 6K, 27K and 64K.
4. Kernel work on the dense path (24 ms a token) and the expert kernels.
5. Quants: 2.65, 3.17, 3.65 and 4.17 bpw of `turboderp/Qwen4-35B-A3B-exl3`.
6. The start script on port 8081.
