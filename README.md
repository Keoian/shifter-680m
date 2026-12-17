# shifter-windows-radeon-5500m

**Qwen4-35B-A3B on an 8 GB, 50 W laptop GPU, on Windows.** This repository ports
Shifter's pure-Vulkan inference engine to **Windows** and tunes it for the **AMD Radeon Pro
5500M** (RDNA1, `gfx1012`, 8 GB, in the 2019 16-inch MacBook Pro), with an OpenAI-compatible
server, pictures, a 262K-token context and a chat page.

It is a fork of [`milkboyinchina/shifter-680m`](https://github.com/milkboyinchina/shifter-680m)
(RDNA2, Linux), itself a fork of [`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m)
(RDNA3, Linux). That fork's README is kept as [`README.upstream-680m.md`](README.upstream-680m.md)
and the original 780M README as [`README.upstream-780m.md`](README.upstream-780m.md).

- **The whole story** (machine, results, every change and its gain, what was tried and left):
  [`docs/RADEON_PRO_5500M_HISTORY.md`](docs/RADEON_PRO_5500M_HISTORY.md)
- **The lab notebook** (every measurement, every switch): [`docs/RADEON_PRO_5500M.md`](docs/RADEON_PRO_5500M.md)
- **The coding test** (the 24 tasks, how they are graded, every run): [`docs/CODING_TEST.md`](docs/CODING_TEST.md)
- **Next steps:** issue #1

> [!IMPORTANT]
> Tested on **one** machine: a 2019 16-inch MacBook Pro under Windows 11 (Boot Camp), Core
> i9-9980HK, 32 GB DDR4-2667, Radeon Pro 5500M 8 GB on AMD's driver 23.9.3. Most of the
> speedups switch on only under **AMD's own driver**; other RDNA1 cards (RX 5500/5600/5700)
> should work but are untested.

## Results

Through the server: fixed prompts (a document and "summarize"), 300-token answers, greedy
decoding, same laptop for every column.

| | first working port | **this repository** | PolyStrata, same model (UD-Q3_K_XL) | llama.cpp Vulkan |
|---|---:|---:|---:|---:|
| Reading, 1K tokens | 248 tok/s | **498–549** | 146 | 88 |
| Reading, 6K | 286 | **640–667** | 210 | 58 |
| Reading, 27K | 279 | **631–657** | 213 | 27.6 |
| Reading, 61K | 267 | **545** | 213 | 17.2 |
| Writing, 1K | 25.8 tok/s | **45–59** | 29.0 | 12.8 |
| Writing, 6K | 22.4 | **51–52** | 24.2 | 11.8 |
| Writing, 27K | 19.9 | **38–44** | 24.0 | 11.2 |
| Writing, 61K | 18.5 | **33.5** | 19.5 | 9.0 |
| Largest context | 81,920 | **262,144** | 262,144 | 16K as configured |

On the command line, continuing a document (latest build):

| Context | Reading | Writing |
|---|---:|---:|
| 6K | ~731 tok/s | ~71–72 tok/s |
| 27K | ~690 | ~57–61 |
| 65K | ~655–668 | ~46–55 |
| 245K | ~502 | ~23 |

Pictures (first token through the server): 1024×768 in **4.2 s**, 1920×1080 in **10.9 s**.
About 12.8 GB of RAM stays free while serving.

## Quality

| Check | Result |
|---|---|
| Perplexity, 24 chunks of 512 tokens | **3.610** before the speed work; every change since was checked against it or against the 65K text below |
| Perplexity over a 65,536-token text | **1.4002**; every change that rounds differently was compared here position by position, and each stayed within its error (shifts of 0.0002 to 0.0007 nats a token) |
| [Coding test](docs/CODING_TEST.md), 24 tasks | **23 of 24** greedy, **90 of 96** sampled at temperature 0.7; 82-90 of 96 on every build |
| 8-bit KV cache against 16-bit | 1.4005 against 1.4004 over 65K tokens; coding test unchanged |
| 6-bit (rotated) delta-net weights against 8-bit | +0.0007 ± 0.0007 nats a token over 65K tokens |
| 262K context | over a 262K text, every 16K block past 131K scores better with the whole context than with half |
| Pictures | printed text, colours and shapes read back correctly at 1024×768 and 1080p |

Quants compared on this card: **3.17 bpw** (used) scored 3.610; 4.17 bpw scored 3.602, no
measurable gain, and was a third slower; 2.65 and 3.65 bpw have no kernels for their expert
widths.

## How it was tested

- **Same text, or a quality check.** A speed change must give the same output (hash of the
  generated text at 2K–27K), or pass a position-by-position perplexity comparison over a 65K
  text. Rounding may change if perplexity stays within noise; bigger changes also get the
  coding test.
- **Alternating order** (on, off, off, on) so the card warming up can't pose as a gain, with
  each timed run starting at 66 °C or below.
- **Engine, not bench.** A kernel that is faster in isolation is kept only if the engine is
  faster with it on the same text.
- **Compiler output.** The driver prints each shader's registers and instructions
  (`SHIFTER_DUMP_STATS=1`, `SHIFTER_DUMP_ISA=<shader>`); several wins came from reading it.

## What worked

The biggest items; [the history](docs/RADEON_PRO_5500M_HISTORY.md) has all of them with numbers.

- **Four correctness bugs** fixed first: a fence left signaled after a sparse bind (hung
  AMD's Windows driver), two in sparse attention's top-k (a race, and pools dropped past
  8,192 tokens), and a cross-lane sum AMD's compiler dropped.
- **Experts placed by a use profile**, a run-time expert cache, and "guests" (copies of
  host experts in memory only reading uses): 18% → 66–69% of expert reads from card memory.
- **Experts not in card memory computed on the CPU** (4 threads, bit-identical): +8–10%
  writing at every context; and an automatic switch that gives the card more of them back
  when the CPU throttles: up to +25% writing under sustained load, no cost otherwise.
- **Layer-major prefill** with the next layer's experts copied on the transfer queue.
- **The 8-bit accumulating dot instruction** in the matrix kernels: 4.4 → 9.3 TOPS.
- **Sparse attention** rewritten in steps: pipelined, scores over 8 lanes, two pools a
  barrier, half-precision and then 8-bit query × key products: 11.85 → 7.83 s of attention
  on a 27K read.
- **8-bit KV cache**: +12% writing at 65K, and room for 262K.
- **6-bit rotated delta-net weights**, faster projection kernels, a faster output head and
  delta-net recurrence, and the fence polled instead of slept on (+6%).
- **The picture encoder in card memory only while pictures come**, borrowing the reading
  pass's buffers: pictures 2.8–3.4× faster than before, no memory held between requests.

## What didn't

All measured; reasons in [the history](docs/RADEON_PRO_5500M_HISTORY.md#7-what-didnt-work-tried-and-left).

- 4-bit experts (no quality gain, a third slower).
- Deeper drafts than 4 tokens.
- 128-token expert tiles.
- Column sums for experts.
- Several rewrites of the small writing kernels.
- Sparse attention sharing pools between tokens.
- A `v_dot2` writing-path scorer: twice as slow at 65K, because of register pressure.
- Larger or smaller prefill chunks than 2,048.
- More or fewer CPU experts per layer than 3.
- Better expert prediction.
- Picture encoding on the CPU: 10–16× slower than the GPU.
- llama.cpp's Vulkan picture encoder: it lost the device on this driver.

## Requirements

- Windows 10 or 11, an RDNA1 Radeon with **AMD's own driver** (tested: 23.9.3), 32 GB RAM, a
  CPU with AVX2, and about 27 GB of disk for the files below.
- To build: Visual Studio (its C++ libraries, found through `vcvars64.bat`), the
  [Vulkan SDK](https://vulkan.lunarg.com/) with `VULKAN_SDK` set, a `clang++` that targets
  the MSVC ABI (we use the one in AMD's ROCm SDK for Windows), Git Bash for the shader build,
  and Python 3 with `numpy tokenizers jinja2 pillow`.

Files (the `SHIFTER_*` variables of the start script point at them):

| Variable | What | From |
|---|---|---|
| `SHIFTER_MODEL` | Qwen4-35B-A3B EXL3, revision `3.17bpw_h4_ng8` (15 GB) | [`turboderp/Qwen4-35B-A3B-exl3`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3) |
| `SHIFTER_ENGRAM` | the n-gram ("engram") rows | [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF): we read them from the second part of the UD-Q3_K_XL GGUF (11.5 GB) |
| `SHIFTER_PROFILE` | expert use counts, so the most used start in card memory (optional) | recorded on a long text; ours came from PolyStrata |
| `SHIFTER_MMPROJ` | the picture encoder, Q8_0, F16 or BF16 (optional; `none` turns pictures off) | `mmproj-F16.gguf` (0.9 GB) in Unsloth's repository; we use a Q8_0 conversion (0.6 GB) |

## Build and run

```bat
rem shaders (Git Bash, with the Vulkan SDK's bin on PATH):
rem   sh src/shaders/build.sh build/spv
set CLANGXX=<path to clang++.exe>
build-win.bat all

python -m venv .venv
.venv\Scripts\pip install numpy tokenizers jinja2 pillow

set SHIFTER_MODEL=<folder of the EXL3 model>
set SHIFTER_ENGRAM=<engram GGUF>
set SHIFTER_PROFILE=<expert-profile.txt>
set SHIFTER_MMPROJ=<mmproj GGUF, or none>
run-qwen4-8081.bat
```

The server listens on `http://127.0.0.1:8081/v1` (OpenAI-compatible, streaming, tool calls,
pictures; model name `qwen4-35b-a3b`). With a key on one line in `api-key.txt` beside the
script (it is not tracked by git), it serves the network and requires that key. A browser
opening `http://<host>:8081/` gets a chat page.

The start script sets the measured best: 262,144 tokens of context, prefill chunks of 2,048,
four drafts a step, four CPU threads for experts (at most 3 a layer), the 8-bit KV cache, the
6-bit delta net, sparse attention mode 2, pictures capped at 1080p of area. Everything else
the engine turns on by itself under AMD's driver; each has an `=0` switch, listed in the
script and in the lab notebook.

## Limits

- **One GPU.** With several cards, `ENGINE_GPU_DEVICE` picks the first whose name matches.
- **Never more than 2 GiB in one buffer** on this driver: a larger one is created without
  error and its first write hangs the card until a cold boot. The engine refuses them.
- **AMD's own driver.** Under other Vulkan drivers (Mesa's RADV on Linux) most of the
  speedups stay off; the Linux `Makefile` is upstream's and this fork has not been tested there.
- **Heat.** Without good cooling the CPU drops to about 1 GHz under load and the card cuts
  its own power; reading slowed by up to a third in a 40-minute soak (the CPU switch
  recovers part of the writing speed).
- Conversation snapshots stay in memory with the 8-bit KV cache (no snapshot files).

## Acknowledgments & License

- **milkboyinchina** for [`shifter-680m`](https://github.com/milkboyinchina/shifter-680m), the
  RDNA2 fallback paths this port started from.
- **busterwood** for [`shifter-780m`](https://github.com/busterwood/shifter-780m), the
  pure-Vulkan engine.
- **Yufeng Huang** ([`@yufenghuang`](https://github.com/yufenghuang)) for
  [Shifter](https://github.com/yufenghuang/shifter) and the SQ4/SHI quantization formats.
- **turboderp** ([`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3)) for
  EXL3 and [`turboderp/Qwen4-35B-A3B-exl3`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3).
- **Qwen Team** for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B).
- **Unsloth** for the Qwen4 engram and picture encoder files in
  [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).
- **Ashley Hart** ([`ashhart/TensorFold`](https://github.com/ashhart/TensorFold)) for the
  FlashAttention and sparse paged-KV ideas upstream builds on.

Apache License 2.0; see [`LICENSE`](LICENSE). `third_party/nlohmann/json.hpp` is MIT-licensed.
