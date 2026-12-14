# shifter-680m

A fork of **[`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m)** that ports
Shifter's pure-Vulkan engine to **AMD RDNA2** GPUs, headlined by the **Radeon 680M (`gfx1035`,
Rembrandt, 12 CUs)**. RDNA2 has no `VK_KHR_cooperative_matrix`, so this fork adds Wave32 fallback shaders
for prefill, attention, EXL3 GEMM, and the ViT vision path, gated behind
`cooperativeMatrix == false` so the upstream RDNA3/WMMA code paths are left untouched.

All credit for the engine, the quantization formats, and the RDNA3/WMMA implementation goes
upstream. Upstream's 780M README is preserved verbatim as
**[`README.upstream-780m.md`](README.upstream-780m.md)**, and the full RDNA2 port — Wave32
prefill GEMMs, FlashAttention, MTP verify and ViT vision — is proposed upstream as
**[PR #29](https://github.com/busterwood/shifter-780m/pull/29)** (it supersedes the earlier,
narrower PR #11, which is closed).

- **Architecture (what this fork adds):** [`docs/shifter-680m-architecture.md`](docs/shifter-680m-architecture.md)
- **Performance (measured 680M numbers):** [`docs/shifter-680m-performance.md`](docs/shifter-680m-performance.md)
- **Real agent-harness demo (Pi vs llama.cpp, same task):** [`results/2026-12-13-binary-star-pi/`](results/2026-12-13-binary-star-pi/)
- **User guide (build, run, memory, troubleshooting):** [`docs/shifter-680m-user-guide.md`](docs/shifter-680m-user-guide.md)

> [!IMPORTANT]
> Tested on **one** machine: a GMKtec K16 (Ryzen 7 7735HS, Radeon 680M, 32 GB LPDDR5-6400,
> 8 GB UMA carve). Numbers are specific to that box and that memory subsystem; see the
> performance page for the full test conditions and caveats.

## Upstream vs This Fork

| | Upstream `shifter-780m` | This fork `shifter-680m` |
|---|---|---|
| Target GPU | Radeon 780M / `gfx1103` (**RDNA3**, WMMA) | Radeon 680M / `gfx1035` (**RDNA2**, no cooperative matrix) |
| Compute path | `VK_KHR_cooperative_matrix` WMMA shaders | Wave32 `dp4a`/FP32-FMA `*_rdna2.comp` fallbacks |
| Prefill attention | transposed WMMA FlashAttention | dense + grouped sparse-QSA FlashAttention, `BM=16`/`BN=64`, `D=256` |
| EXL3 / INT8 / BF16 GEMM | WMMA tiles | Wave32 GEMMs (`exl3_gemm_rdna2`, `gemm_i8_rdna2`, `gemm_bf16_rdna2`, HC up-mix) |
| Vision (`--mmproj`) | WMMA ViT | `vit_gemm_f16_rdna2` + `vit_attn_rdna2` (0 spills) |
| VRAM allocation | upstream order | VRAM-first KV/QSA commit on `!hasCoop` (avoids the 2 s `amdgpu` ring-timeout / `MODE2` wedge) |
| Verified model | Qwen4-35B-A3B (SHI4, EXL3 4.17bpw), Qwen3.6, Inkling-2 | **Qwen4-35B-A3B EXL3 3.17bpw + IQ4_NL engram** (text 4K–131K, MTP, vision) |
| RDNA3 code paths | reference | **unchanged** — 0 `Makefile` lines, 19/19 WMMA shaders byte-identical (static audit; no 780M silicon was available here) |
| HSA/HIP add-in | optional `WITH_HSA=1` | **not supported on RDNA2** (hardcodes `gfx1103`); pure-Vulkan build only |

## Headline 680M results

Qwen4-35B-A3B, EXL3 3.17bpw + `IQ4_NL` engram, MTP speculative decoding, `temperature 0`.

| Workload | `shifter-680m` | `llama.cpp` Vulkan (same box) | Ratio |
|---|---:|---:|---:|
| prefill 3.5K (`--spec-k 3`) | **522.4 tok/s** | 142.2 tok/s | **3.67×** |
| prefill 3.5K (`--spec-k 0`) | **528.6 tok/s** | — | — |
| prefill 1K | **433.9 tok/s** | — | — |
| decode 1-token, 1K | **14.60 tok/s** | 15.46 tok/s | 0.94× |
| decode MTP `K=4`, 1K | **34.00 tok/s** | 15.46 tok/s (1-token) | **2.20×** |
| prefill 1K / 4K / 27.5K / 64K | **437.8 / 495.4 / 440.8 / 364.8** | 129.4 / 153.0 / 125.6 / 97.8 | **3.24–3.73×** |
| decode 1K / 4K / 27.5K / 64K | **28.4 / 24.3 / 23.1 / 22.8** | 18.5 / 18.3 / 16.2 / 15.6 | **1.33–1.53×** |
| 128K context (single-rep ladder) | **293.0 tok/s** prefill, **20.9 tok/s** decode, VRAM **7,987 / 8,192 MiB** | — | — |
| vision (`--mmproj`) | 1,024–2,040 vis tokens, 3.5–9.5 s encode, VRAM peak 7,910 / 8,192 MiB | — | — |

**Test box:** GMKtec K16, Ryzen 7 7735HS, Radeon 680M `gfx1035` (RDNA2, 12 CUs),
32 GB LPDDR5-6400 (51.2 GB/s wire max), 8 GB UMA carve, Mesa RADV 26.0.8, `powersave`
governor. Warmup discarded + 3 measured reps, medians; streaming head-to-head with thinking
off, prefix cache disabled on both sides, unique leading nonce per rep. `llama.cpp` runs its
recommended MTP depth-1 IQ3_XXS GGUF profile and `shifter-680m` its recommended `--spec-k 4`
EXL3 3.17bpw profile, so the decode
comparison is "best daily-driver config each", not an equal-algorithm benchmark. Full tables,
ranges, memory envelopes and reproduction commands:
[`docs/shifter-680m-performance.md`](docs/shifter-680m-performance.md).

## Quick Start (Radeon 680M)

Prerequisites: Linux with **Mesa RADV**, `g++` (C++20), `glslc` ≥ 1.4.x (Vulkan SDK), Python
3.10+, **32 GB RAM with an 8 GB UMA carve**, and ~40 GB of fast SSD (≈17 GB weights + ≈22 GB
engram + ≈0.9 GB vision projector). Do **not** build with `WITH_HSA=1` on RDNA2.

### 1. Build

```sh
git clone https://github.com/milkboyinchina/shifter-680m.git
cd shifter-680m

export PATH="$HOME/.local/opt/vulkan-sdk/1.4.363.1/x86_64/bin:$PATH"   # glslc with integer-dot-product
make -j"$(nproc)"

python3 -m venv .venv
.venv/bin/pip install numpy tokenizers jinja2 pillow huggingface_hub
```

`make` builds `build/engine` and compiles every SPIR-V shader, including the RDNA2
`*_rdna2.spv` fallbacks.

### 2. Download Qwen4-35B-A3B (EXL3 3.17bpw + engram)

```sh
# weights (~17 GB, direct safetensors load, no conversion)
.venv/bin/hf download turboderp/Qwen4-35B-A3B-exl3 \
  --revision 3.17bpw_h4_ng8 --local-dir models/qwen4-exl3-3.17bpw

# SSD-backed engram table (~22 GB, streamed from NVMe)
.venv/bin/hf download unsloth/Qwen4-35B-A3B-GGUF \
  engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --local-dir models/qwen4

# optional: vision projector (~899 MB)
.venv/bin/hf download unsloth/Qwen4-35B-A3B-GGUF \
  mmproj-F16.gguf --local-dir models/qwen4
```

### 3. Serve

```sh
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
  .venv/bin/python serve.py \
    --model models/qwen4-exl3-3.17bpw \
    --engram models/qwen4/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file \
    --capacity 131072 \
    --spec-k 4 --mtp-vocab 65536 \
    --host 127.0.0.1 --port 8001
```

Add `--mmproj models/qwen4/mmproj-F16.gguf` for images (use `--capacity 32768`–`65536` when
vision is enabled; 131K + vision is unproven on 8 GB of VRAM). `serve.py` has **no built-in
authentication** — keep it on loopback or put it behind an authenticated proxy.

### 4. Test

```sh
curl -s http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "Explain why unified memory helps local MoE inference in two sentences."}],
    "enable_thinking": false,
    "max_tokens": 128,
    "temperature": 0
  }'
```

Recommended flags, memory limits, `MODE2`-reset troubleshooting and the on-demand
load/unload pattern are in [`docs/shifter-680m-user-guide.md`](docs/shifter-680m-user-guide.md).

## Other RDNA2 GPUs and APUs

Nothing in this fork keys off the 680M. The RDNA2 path is chosen by a **capability**, `hasCoop =
gpu_.info().cooperativeMatrix` (`src/vk.cpp`, `src/model.cpp`, `src/qwen4.cpp`), which every
`*_rdna2.comp` dispatch follows. There is no `gfx1035` string, no device-ID and no `REMBRANDT`
check in the engine or the shaders, so the rest of the `gfx103x` family falls into the same code
path automatically.

**Only the 680M has actually executed this code.** Everything below is a capability audit plus a
proportional estimate — useful for deciding whether a part is worth trying, not a result.

### 1. The capability gate (why the rest of RDNA2 qualifies)

| Requirement | Where it is used | `gfx103x` status |
|---|---|---|
| `VK_KHR_cooperative_matrix` **absent** | picks `*_rdna2` GEMM / FlashAttention / ViT pipelines over the WMMA ones | Mesa RADV enables cooperative matrix only on **GFX11+** (`radv_cooperative_matrix_enabled()`), so *all* RDNA1/RDNA2 (`gfx101x`/`gfx103x`) land on the RDNA2 path by construction |
| `minSubgroupSize = 32` **and** `COMPUTE` in `requiredSubgroupSizeStages` | every compute pipeline is created with `requiredSubgroupSize = 32` + `REQUIRE_FULL_SUBGROUPS` (`src/vk.cpp`) | RADV: `minSubgroupSize = 32` for `gfx_level >= GFX10`. gfx9/Vega is 64-only with no required-size stages → **Vega and older cannot run this code** |
| `VK_EXT_subgroup_size_control` + Vulkan 1.3 device features (`synchronization2`, `maintenance4`, `scalarBlockLayout`, `vulkanMemoryModel`, …) | device creation | present on all `gfx103x` |
| `shaderInt64`, `bufferDeviceAddress`, `shaderInt8`, `shaderFloat16`, `storageBuffer8BitAccess`, `shaderFloat64` | `buffer_reference` addressing in `common.glsl`, quantized kernels | present on all `gfx103x` |
| `VK_KHR_shader_integer_dot_product` (4×8 packed, signed) | `dp4a` EXL3 / SHI / INT8 GEMMs | present on all `gfx103x` (`integerDotProduct4x8BitPackedSignedAccelerated = 1`) |
| sparse buffer residency *(optional)* | sparse-paged KV; falls back to dense KV when missing | present on all `gfx103x` |
| ~20 GB of GPU-visible memory | weights + KV + batch for the verified checkpoint | **not** device-generic — see the fit column below |

Scope notes: this assumes **Mesa RADV**. A driver that advertised cooperative matrix on `gfx103x`
would send the engine down the WMMA path, which RADV/ACO cannot assemble on these chips at all.
RDNA1 (`gfx101x`) meets the same gates on paper; it is untested and the `dp4a` kernels were never
exercised there.

### 2. Estimated throughput — **not measured**

**Scope:** Qwen4-35B-A3B, EXL3 3.17 bpw + `IQ4_NL` engram only (the verified checkpoint),
`--capacity 4096`, `temperature 0`, default `ENGINE_SPEC_CONF`; `pp` = 3,584-token prefill,
`tg` = 1K-prompt `--gen 256` (commands: [performance page](docs/shifter-680m-performance.md) §6).
Other checkpoints need their own anchor — bytes/token track bpw, ALU/token tracks active params.

**Derivation.** The 680M's measured profile (performance §4) says prefill is compute-bound and
decode is DRAM-bound, so each estimate scales by the resource that binds it:

| Term | Formula | 680M check |
|---|---|---|
| `pp` | `522.4 × (CU/12) × (GHz/2.2)` — compute-bound; weights stream at only 0.2–7 GB/s | 522 |
| `tg` DRAM | `14.60 × (BW/51.2 GB/s)` — 73 % of wire, 2.56 GB read per token | 14.6 |
| `tg` ALU | `≈ 3.3 × CU × GHz` — 6.5 G weights/token × ~3 ops ÷ (CU × 64 lanes × GHz) | 87 |
| `tg` | `min(DRAM, ALU)` | 14.6 |
| `tg` MTP `K=4` | ×2.33 when DRAM-bound, ×1.5–2 when ALU-bound | 34.0 |

The ALU row is what keeps the 2-CU entry honest: at 3.17 bpw decode touches ~6.5 G weights/token and
EXL3 trellis + `dp4a` costs ~3 ALU ops each, so 2 CU @ 2.2 GHz caps near 14 tok/s however fast its
memory is.

**All rows: same checkpoint; `pp` = 3.5K-token prefill, `tg` = 1K-prompt `--gen 256`; `tg`/`pp` assume full VRAM residency — see §3 for the spilled case.**

| GPU | Class | gfx | CUs | boost | mem BW | est. `pp` 3.5K | est. `tg` 1-tok | est. `tg` MTP `K=4` | Verified checkpoint fits? |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **Radeon 680M** | iGPU | `gfx1035` | 12 | 2.2 GHz | 51.2 GB/s | **522** *(measured)* | **14.6** *(measured)* | **34.0** *(measured)* | **Yes** — verified on 8 GB carve + 32 GB RAM |
| Radeon 660M | iGPU | `gfx1035` | 6 | 1.9 GHz | 38.4 GB/s | ≈ 226 | ≈ 11 | ≈ 26 | Only a 32 GB laptop with a ≥4 GB carve; most 660M boxes are 16 GB → no |
| Radeon 610M (Ryzen 7000 desktop) | iGPU | `gfx1036` | 2 | 2.2 GHz | 89.6 GB/s | ≈ 87 | ≈ 5–10 ‡ | ≈ 10–20 ‡ | Yes on a 32–64 GB desktop (large carve possible), but very slow |
| Van Gogh / Steam Deck | iGPU | `gfx1033` | 8 | 1.6 GHz | 88 GB/s | ≈ 253 | ≈ 25 † | ≈ 58 † | No — 16 GB shared, weights alone are ~16.6 GiB |
| RX 6600 XT | dGPU | `gfx1032` | 32 | 2.6 GHz | 256 GB/s | ≈ 1,640 | ≈ 73 ‡‡ | ≈ 170 ‡‡ | No — 8 GB, ~11 GB spills; real decode ≈ 5–9 tok/s (PCIe x8) |
| RX 6700 XT | dGPU | `gfx1031` | 40 | 2.4 GHz | 384 GB/s | ≈ 1,920 | ≈ 110 ‡‡ | ≈ 255 ‡‡ | No — 12 GB, ~7 GB spills; real decode ≈ 15–20 tok/s |
| RX 6800 XT | dGPU | `gfx1030` | 72 | 2.25 GHz | 512 GB/s | ≈ 3,200 | ≈ 146 ‡‡ | ≈ 340 ‡‡ | Marginal — 16 GB, ~3–6 GB spills; real decode ≈ 20–35 tok/s |
| RX 6900 XT | dGPU | `gfx1030` | 80 | 2.25 GHz | 512 GB/s | ≈ 3,560 | ≈ 146 ‡‡ | ≈ 340 ‡‡ | Marginal — 16 GB, same spill; same ≈ 20–35 tok/s |
| **Radeon Pro W6800** | dGPU | `gfx1030` | 60 | 2.24 GHz | 512 GB/s | ≈ 2,660 | ≈ 146 | ≈ 340 | **Yes** — 32 GB; the only RDNA2 dGPU with room for the checkpoint |

† Van Gogh: bandwidth term only; sustained clocks sit under the 1.6 GHz boost.
‡ 610M: ALU-bound (see the derivation) — the 25.5 tok/s bandwidth term is unreachable, and `pp` is
optimistic too since per-layer submission overhead matters at 2 CUs.
‡‡ dGPU: full-VRAM-residency figure. The fit column and §3 give the spill result; `pp` survives
spilling much better than `tg` only at long chunks (a 4,096-token chunk amortises one weight read —
1K prefills lose far more).

Expect ±25 % on `pp`, ±30 % on `tg`. Cross-check: the model predicts ≈640 tok/s of Wave32 prefill at
780M clocks, and upstream measures 1,005–1,205 tok/s with WMMA.

### 3. What happens when the checkpoint does not fit

**The engine has no expert cache and no CPU compute path.** `qwen4_upload_weights` splits once at
load: always-read tensors (attention/GDN/HC/shared/router/head) claim device-local 1 GiB arenas
first, routed `moe.experts.*` cores after. `Gpu::alloc()` falls back to `HOST_VISIBLE`, so overflow
stays resident and the shaders read it in place through buffer device addresses — all 256 experts
per layer remain addressable, with no LRU, hot-set tracking, prefetch or promotion. On an APU that
memory is the same DRAM; on a dGPU it is system RAM behind PCIe. The PLE **engram** (SSD → CPU ring
cache → per-token GPU region) is the only streamer, and it streams an embedding table, not weights.

So the table above is a full-residency figure. Spill is paid per read, and a 4,096-token prefill
chunk reads each weight once while a decode token reads only the active experts (~3 of 256 per
layer), so `pp` degrades far less than `tg` — but only at long chunks:

| VRAM | spilled experts | `pp`, 4K chunk | `pp`, 1K chunk | `tg` 1-tok | `tg` MTP |
|---:|---:|---:|---:|---:|---:|
| 32 GB (W6800) | 0 | ≈ 2,660 | ≈ 2,660 | ≈ 146 | ≈ 340 |
| 16 GB (6800/6900 XT, x16) | ~3–6 GB | −10…−12 % | −33…−36 % | ≈ 20–36 | ≈ 2× (unverified) |
| 12 GB (6700 XT, x16) | ~7 GB | −14 % | −40 % | ≈ 15–20 | ≈ 2× (unverified) |
| 8 GB (6600 XT, **x8**) | ~11 GB | −31 % | −64 % | ≈ 5–9 | ≈ 2× (unverified) |

Two caveats on top of the table's ±30 %: the dominant unknown is **effective PCIe read bandwidth**
(assumed ~20 GB/s coalesced on 4.0 x16, half on x8, and scattered expert reads can halve it again),
and the exact split is only known after a run (`mem_info_vram_used` vs `mem_info_gtt_used`). Treat
these as **±50 %** — enough to conclude "a spilling card will not beat the 680M", not to predict a
number. MTP is the least certain cell: a verify round reads the active set once, so its amortisation
is bandwidth-side and should roughly carry over, but no spilling card has measured it.

### 4. Choosing the device and validating a new part

```sh
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json   # RADV, not llvmpipe
MESA_VK_DEVICE_SELECT=list vulkaninfo                             # PCI ids, if you have >1 GPU
MESA_VK_DEVICE_SELECT=1002:1681 vulkaninfo --summary              # then pin the one you want
```

The engine has no device-index flag: it takes the first integrated-or-discrete Vulkan device, so on
a laptop with an APU plus a dGPU you must pin the device with `MESA_VK_DEVICE_SELECT`.
`ENGINE_GPU_QUEUE=gfx` switches the engine off the async-compute queue if a part exposes one.

First run on a new `gfx103x` part, in this order:

1. The startup line must read `cooperative matrix 0` and `int8 dot accelerated 1`, e.g.
   `vk: AMD Radeon 680M (RADV REMBRANDT), device-local 8.00 GiB …, int8 dot accelerated 1,
   cooperative matrix 0, sparse 1, push 256, …`.
2. `SHIFTER_DUMP_STATS=1 ./build/engine …` — every pipeline must report `sg=32`, `Scratch = 0` and
   no SGPR/VGPR spills beyond the two flagged FlashAttention kernels.
3. `--check-decode` / `--check-verify` for numerics before any throughput claim.
4. Only then benchmark, with the protocol in
   [`docs/shifter-680m-performance.md`](docs/shifter-680m-performance.md) §6 (warmup + 3 reps,
   unique nonce, `rings = 0`, `MODE2 = 0`) and report it as a new data point — the estimates above
   are exactly what a real measurement should replace.

## Radeon 780M / RDNA3 users

This fork's `master` contains **both** paths and does not modify the RDNA3 one: the `Makefile`
is unmodified and all 19 upstream WMMA shaders are byte-identical to `27a9eda` (static audit;
no 780M silicon was available here). Upstream remains the tested 780M target — read
[`README.upstream-780m.md`](README.upstream-780m.md),
[`ARCHITECTURE.md`](ARCHITECTURE.md), and [`PERFORMANCE.md`](PERFORMANCE.md). 780M maintainers
can exercise the RDNA2 fallbacks on real hardware with `ENGINE_NO_WMMA=1`.

## Documentation

- **[`docs/shifter-680m-user-guide.md`](docs/shifter-680m-user-guide.md)** — hardware-agnostic
  680M/RDNA2 build, install, serving, memory budget, and troubleshooting guide.
- **[`docs/shifter-680m-architecture.md`](docs/shifter-680m-architecture.md)** — exactly what
  this fork adds versus upstream, the capability gate, VRAM-first allocation, correctness
  gates, and the RDNA3 invariance guarantee.
- **[`docs/shifter-680m-performance.md`](docs/shifter-680m-performance.md)** — measured 680M
  results, test conditions, bandwidth analysis, and reproduction commands.
- **[`results/2026-12-13-binary-star-pi/`](results/2026-12-13-binary-star-pi/)** — the same
  byte-exact three.js coding task run end-to-end through Pi 1.8.0 against this fork and
  against `llama.cpp` on the same box: both unmodified HTML outputs, screenshots, per-call
  telemetry, and [`analysis.md`](results/2026-12-13-binary-star-pi/analysis.md) with the
  verdict and caveats (deployed-stack comparison, not a same-weights engine A/B).
- **[`SERVING.md`](SERVING.md)** — full `serve.py` / `build/engine` CLI reference, SSE
  extensions, tool calling, and OpenCode configuration.
- **[`BRANCHES.md`](BRANCHES.md)** — every branch in this fork and upstream, which PR each
  one feeds, and the upstream PRs that touch the same files.
- **[`docs/qwen4.md`](docs/qwen4.md)**, [`docs/inkling2.md`](docs/inkling2.md),
  [`docs/qwen36.md`](docs/qwen36.md) — per-model technical details (only Qwen4 is verified on
  680M).
- **Upstream 780M docs:** [`README.upstream-780m.md`](README.upstream-780m.md),
  [`ARCHITECTURE.md`](ARCHITECTURE.md), [`PERFORMANCE.md`](PERFORMANCE.md),
  [`INT4.md`](INT4.md).

## Acknowledgments & License

- **busterwood** for [`shifter-780m`](https://github.com/busterwood/shifter-780m), the upstream
  pure-Vulkan engine this fork is based on.
- **Yufeng Huang** ([`@yufenghuang`](https://github.com/yufenghuang) / [`hif1000`](https://huggingface.co/hif1000))
  for [Shifter](https://github.com/yufenghuang/shifter), the SQ4/SHI native-integer
  quantization format ([arXiv:2611.33080](https://arxiv.org/abs/2611.33080)), and
  [`hif1000/Qwen3.6-35B-A3B-SQ4-GGUF`](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF).
- **turboderp** ([`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3)) for EXL3
  trellis quantization and [`turboderp/Qwen4-35B-A3B-exl3`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3).
- **Qwen Team** for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B).
- **Unsloth** for the Qwen4 engram & `mmproj-F16.gguf` companion weights in
  [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).
- **Ashley Hart** ([`ashhart/TensorFold`](https://github.com/ashhart/TensorFold)) for RDNA3
  transposed register-softmax FlashAttention and Vulkan sparse virtual paged KV inspiration.

Apache License 2.0 — see [`LICENSE`](LICENSE). Third-party `third_party/nlohmann/json.hpp` is
MIT-licensed.
