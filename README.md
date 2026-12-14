# shifter-680m

A fork of **[`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m)** that ports
Shifter's pure-Vulkan engine to **AMD RDNA2** GPUs, headlined by the **Radeon 680M (`gfx1033`,
12 CUs)**. RDNA2 has no `VK_KHR_cooperative_matrix`, so this fork adds Wave32 fallback shaders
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
| Target GPU | Radeon 780M / `gfx1103` (**RDNA3**, WMMA) | Radeon 680M / `gfx1033` (**RDNA2**, no cooperative matrix) |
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

**Test box:** GMKtec K16, Ryzen 7 7735HS, Radeon 680M `gfx1033` (RDNA2, 12 CUs),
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
