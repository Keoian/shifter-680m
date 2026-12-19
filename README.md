# shifter-windows-radeon-5500m

**Qwen4-35B-A3B on an 8 GB, 50 W laptop GPU, on Windows.** This repository ports
Shifter's pure-Vulkan inference engine to **Windows** and tunes it for the **AMD Radeon Pro
5500M** (RDNA1, `gfx1012`, 8 GB, in the 2019 16-inch MacBook Pro), with an OpenAI-compatible
server, pictures, a 393,216-token context and a chat page.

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

## Speed by context length

### On the command line (latest build, continuing a document)

| Context | Reading | Writing |
|---|---:|---:|
| 6K | ~731 tok/s | ~71–72 tok/s |
| 27K | ~690 | ~57–61 |
| 65K | ~655–668 | ~52–56 |
| 98K (14 Dec build) | 418 | 21.5 |
| 126K (14 Dec build) | 443 | 22.1 |
| 245K | ~502 | ~23 |
| 327K (8-bit values) | 406 | 21.4 |
| 384K (4-bit values) | 318 | 24.3 |

The 98K and 126K rows are from an older build, on a text that repeats itself (which flatters
writing); every row since then reads faster. Reading 126K tokens took 284 s on that build. The
rows up to 245K were measured with 8-bit keys and values; with the default 4-bit values the same
reads and writes measured the same within noise at 6K, 27K and 65K (sparse attention +2% GPU
time at 65K). Through the server a 385K-token turn read at 424 tok/s.

### Through the server (chat answers)

Fixed prompts (a document and "summarize"), 300-token answers, greedy decoding, the same
laptop for every column:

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
| First token, 1K / 6K (14 Dec) | 4.4 / 22.0 s | **1.9 / 10.5 s** | 7.3 / 29.1 s | 13.3 / 115 s |
| First token, 27K / 61K (14 Dec) | 93 / 230 s | **44 / 105 s** | 121 / 282 s | 938 / 3,559 s |
| Largest context | 81,920 | **393,216** | 262,144 | 16K as configured |

This repository's speed rows are from 15 December (61K from 14 December). llama.cpp ran with
its own default offloading, not tuned; PolyStrata is a tuned engine for the same model.

### Short prompts

Reading 100 tokens takes 0.51 s, 300 tokens 0.78 s, 600 tokens 1.10 s and 1,024 tokens
1.50 s. The last few tokens of every prompt go through the writing path's verify step rather
than a full 40-layer pass, which saves 150–200 ms a request.

### Under sustained load

| Back-to-back requests | Reading 6K / 27K | Writing 6K / 27K |
|---|---:|---:|
| Rested laptop (first request) | 641 / 650 tok/s | 44 / 46 tok/s |
| No cooling pad, after 5 minutes | 428 / 433 | 33 / 31 (swinging 22–40) |
| Cooling pad, after 5 minutes (CPU switch on) | 659 / 601 | 40 / 41 |

Without good cooling the card cuts its own power after a few minutes (reading drops by a
third) and the CPU falls to about 1 GHz. The CPU switch (`ENGINE_CPU_ADAPT`) recovers part of
the writing speed: +13–16% with the pad under continuous load, up to +25% without it.

### What changes with context

- **Reading** slows slowly with context: attention grows with it while the experts and the
  delta net don't. A 6K prompt reads at ~730 tok/s, 245K at ~500.
- **Writing** slows more: the KV cache (8-bit keys, 4-bit values) needs about 12.1 KiB a token
  (10 attention layers, with the sparse attention's index keys; 3.0 GiB at 262K, 4.5 GiB at
  384K; with 8-bit values 14.6 KiB), and that memory comes from the experts held on the card, so
  more expert reads cross the bus. At the longest contexts (a 245K prompt) the reading pass's own
  buffers are given up too.
- **The text matters for writing.** The draft head guesses chat answers less well (2.9–3.3
  tokens a round) than document continuations (4.0), so the server writes 51–58 tok/s at 6K
  where the command line writes 71.
- **Pictures:** the first token of a 1024×768 picture's answer after 4.2 s, of a 1920×1080
  picture after 10.9 s.
- About 12.8 GB of RAM stays free while serving with pictures on.

### The context ceiling

The model is native to 1,048,576 tokens; this card's 8 GB sets the limit. As the context grows
the engine gives the KV cache, in turn, smaller reading chunks (1,024, then 512 tokens), the
second expert stage, the layer-major store and stage, and every expert arena on the card.
Measured with prompts that nearly fill each capacity (Chrome and VS Code closed):

| Cache | Capacity | Result | Reading | Writing | Lowest RAM free |
|---|---|---|---:|---:|---:|
| **8-bit keys, 4-bit values (the default)** | **393,216** | works | 318 tok/s (392,704 tokens in 20.6 min) | 24.3 tok/s | – |
| 8-bit keys, 4-bit values | 393,216, then a 1080p picture at 387K tokens | works: right answer, first token after 52 s | 424 tok/s for the 385K turn (server) | – | 10.3 GB |
| 8-bit keys, 4-bit values | 425,984 | out of card memory partway through reading | – | – | – |
| 8-bit keys and values | 327,680 | works | 406 tok/s (327,168 tokens in 13.4 min) | 21.4 tok/s | 13.4 GB |
| 8-bit keys and values | 327,680, then a 1080p picture at 321K tokens | works: right answer, first token after 44 s | 435 tok/s for the 319K turn | – | 10.9 GB |
| 8-bit keys and values | 360,448 | out of card memory partway through reading | – | – | 13.4 GB |
| 8-bit keys and values | 393,216 | out of card memory partway through reading | – | – | 13.3 GB |

A picture late in a long conversation gets buffers of its own, mostly in host memory once the
card is full, so it is slower (44–52 s instead of about 11) but works: tested at both ceilings. Near the top, card memory is
fully used: another program taking card memory at that moment can make such a request fail.

## Quality

| Check | Result |
|---|---|
| Perplexity, 24 chunks of 512 tokens | **3.610** before the speed work; every change since was checked against it or against the 65K text below |
| Perplexity over a 65,536-token text | **1.4002**; every change that rounds differently was compared here position by position, and each stayed within its error (shifts of 0.0002 to 0.0007 nats a token) |
| WikiText-2, 100 chunks of 512 | **7.607** with the live settings (4-bit values); 7.648 with 8-bit values, 7.609 with the cache in 16 bits and the approximations below off; see the comparison with Unsloth below |
| [Coding test](docs/CODING_TEST.md), 24 tasks | **23 of 24** greedy, **88 of 96** sampled at temperature 0.7 with the live settings (90 with 8-bit values); 82-90 of 96 on every build |
| 8-bit KV cache against 16-bit | 1.4005 against 1.4004 over 65K tokens; coding test unchanged |
| 4-bit values against 8-bit (the default since 17 Dec) | over the 65K text +0.0004 ± 0.0006 nats a token through the reading path, +0.0006 ± 0.0006 through the writing path; WikiText-2 7.607 against 7.648; snapshot restore exact |
| 6-bit (rotated) delta-net weights against 8-bit | +0.0007 ± 0.0007 nats a token over 65K tokens, +0.0041 ± 0.0019 on 24 × 512 short chunks: the main part of the 0.5% above |
| 262K context | over a 262K text, every 16K block past 131K scores better with the whole context than with half |
| Pictures | printed text, colours and shapes read back correctly at 1024×768 and 1080p |

Quants compared on this card: **3.17 bpw** (used) scored 3.610; 4.17 bpw scored 3.602, no
measurable gain, and was a third slower; 2.65 and 3.65 bpw have no kernels for their expert
widths.

## Accuracy against Unsloth's GGUF in llama.cpp

The most direct comparison available: the same text, the same tokens and the same n-gram
table, two engines and two quants.

- **Text:** WikiText-2's `wiki.test.raw`, the first 100 chunks of 512 tokens (the setup of
  bartowski's published tables for this model), the second half of each chunk scored.
- **llama.cpp:** build b12974, compiled here from source (CPU), with Unsloth's
  `UD-Q3_K_XL` GGUF. Its tokenizer gives exactly our tokens (297,193, no difference).
- **The n-gram ("engram") table** is the same file for both: the IQ4_NL table inside that GGUF.

| Setup | Perplexity |
|---|---:|
| llama.cpp b12974, Unsloth UD-Q3_K_XL | **7.184** ± 0.117 |
| shifter, EXL3 3.17 bpw, cache in 16 bits and approximations off | 7.609 |
| shifter, EXL3 3.17 bpw, live settings (4-bit values) | **7.607** |
| shifter, 8-bit values | 7.648 |
| shifter, all 580 chunks of the test file | 7.619 |
| shifter without the n-gram table | 38.3 |

On a 24-chunk document of our own the two were closer: llama.cpp 3.535 (3.543 with the build
from source), shifter 3.610 with the 3.17 bpw quant and 3.602 with the 4.17 bpw one.

**The two files carry different amounts of information.** "UD-Q3_K_XL" is closer to a 4-bit
quant where it matters:

| Part of the model | Unsloth UD-Q3_K_XL | EXL3 3.17 bpw (ours) |
|---|---|---|
| Experts (33B parameters) | IQ3_S, Q4_K and IQ4_XS: about 4.0 bits | 3 bits |
| Dense weights (1.75B) | Q8_0 | about 7 bits stored, run as 8 (the delta net as 6 in the live settings) |
| Output head | Q6_K, about 6.5 bits | 4 bits |
| Weights in all, without the n-gram table | about 19.4 GB | 15 GB |

**What is and isn't known:**
- shifter with this repository's quant scores about 6% higher perplexity on WikiText-2 than
  llama.cpp with Unsloth's file. How much of that is the 30% fewer bits and how much the
  engines is not separated. A llama.cpp run with an Unsloth file of about our size (3-bit
  experts, such as UD-IQ3_XXS) would separate it.
- The engine's own approximations don't explain it: with the default 4-bit values the live
  settings score 7.607, the same as with the cache in 16 bits and the approximations off (7.609).
- KL divergence against the full-precision model was not measured: it needs the ~70 GB BF16
  model.
- Published numbers from other uploaders don't compare with these: bartowski's BF16 GGUF
  scores 7.536 on WikiText-2's first 100 chunks (llama.cpp b12969; its context size isn't
  stated), worse than Unsloth's 3-bit file above, so files from different uploaders differ by
  more than their quantization.
- shifter can't load Unsloth's GGUF itself: it has no kernels for llama.cpp's IQ3_S, Q4_K,
  IQ4_XS and Q6_K formats.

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
- **8-bit KV cache**: +12% writing at 65K, and room for contexts past 262K; then **4-bit values**
  with a scale for each 32: the cache 17% smaller, the limit 327,680 → 393,216, quality unchanged.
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
pictures; model name `qwen4-35b-a3b`), and also speaks Anthropic's Messages API
(`/v1/messages`, `/v1/messages/count_tokens`) for Claude Code. With a key on one line in
`api-key.txt` beside the script (it is not tracked by git), it serves the network and requires
that key. A browser opening `http://<host>:8081/` gets a chat page.

The start script sets the measured best: 393,216 tokens of context, prefill chunks of 2,048,
four drafts a step, four CPU threads for experts (at most 3 a layer), the KV cache with 8-bit keys and 4-bit values, the
6-bit delta net, sparse attention mode 2, pictures capped at 1080p of area. Everything else
the engine turns on by itself under AMD's driver; each has an `=0` switch, listed in the
script and in the lab notebook.

## Claude Code on the local model

Claude Code can use this server directly. Run it with the server's key in `ANTHROPIC_AUTH_TOKEN`
and a settings file such as this one (`claude --settings <file>`); your own Claude Code settings and
login are left alone:

```json
{
  "model": "qwen4-35b-a3b",
  "permissions": {"defaultMode": "auto"},
  "env": {
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:8081",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "qwen4-35b-a3b",
    "CLAUDE_CODE_SUBAGENT_MODEL": "qwen4-35b-a3b",
    "CLAUDE_CODE_AUTO_MODE_MODEL": "qwen4-35b-a3b",
    "CLAUDE_CODE_AUTO_MODE_SERVER": "0",
    "CLAUDE_CODE_MAX_CONTEXT_TOKENS": "393216",
    "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1",
    "CLAUDE_CODE_ENABLE_PROMPT_SUGGESTION": "false",
    "CLAUDE_CODE_DISABLE_AGENT_PROGRESS_SUMMARIES": "1",
    "CLAUDE_CODE_ENABLE_AWAY_SUMMARY": "0",
    "CLAUDE_CODE_DISABLE_ARTIFACT": "1",
    "CLAUDE_CODE_ENABLE_DESIGN_SYNC": "0"
  }
}
```

Claude Code then compacts at 373,216 tokens. The author's own launchers (which also start the
server and route some models to other machines) are kept in a separate project.

- **Pin Claude Code's version.** Each version changes Claude Code's prompts, which this server
  then has to read again. Running a fixed copy (from Claude Code's own `versions` folder, with
  `DISABLE_AUTOUPDATER=1` in those sessions) keeps the cached prompts valid.
- **Auto mode's safety check runs on the same model.** Through a custom API address Claude
  Code's check normally runs on Anthropic's servers; `CLAUDE_CODE_AUTO_MODE_SERVER=0` makes it
  use Claude Code's built-in two-stage classifier instead, sent to this server. Claude Code
  says that built-in check ends by **16 February 2027**; after that it needs Anthropic's
  server-side check, which a local model cannot give.
- **Prompt caches.** Claude Code's system prompt and tools (21-24K tokens, different for each
  folder because it includes the folder's memory index) and the classifier's prompt (31K) are
  cached on the card and saved to disk, so they are read once, not once a session:
  - **Reading the classifier's prompt cold takes about 55 s.** Claude Code gives a check 60 s,
    so the first check with a new prompt (a first run, or a new frozen version) can time out
    once: the action is refused, Claude retries, and the retry takes 2-7 s. Freezing the copy
    did not move the end date: it is written into the build.
- **Side requests don't cost the conversation.** The engine keeps one conversation in its
  cache. Before a side request (a safety check, a session title) overwrites it, the server
  sets the conversation aside: it copies out only the positions the side request will reach
  past the cached system prompt, and copies them back for the next turn (0.02-0.07 s). Greedy
  answers continuing a conversation are identical with and without a side request in between.
- **Turned off for speed:** prompt suggestions, away and progress summaries (each would keep
  the card busy after every turn), and Claude Code's artifact and design tools (they need the
  claude.ai login this replaces, and their definitions alone are 17K tokens). Session titles
  stay on.

Measured on this laptop:

| | Before | Now |
|---|---|---|
| Turn after a checked action, 86,658-token conversation | about 100 s (62K tokens read again) | 0.4 s (17 tokens) |
| A checked action (both stages), prompts cached | 8 + 11 s | 1.5-1.7 + 3-5 s |
| First turn of a session in a folder seen before | 47 s | 4-5 s |

## Limits

- **One GPU.** With several cards, `ENGINE_GPU_DEVICE` picks the first whose name matches.
- **393,216 tokens of context** at most on an 8 GB card (see [the context ceiling](#the-context-ceiling)); set `SHIFTER_CAPACITY` lower for more margin.
- **Never more than 2 GiB in one buffer** on this driver: a larger one is created without
  error and its first write hangs the card until a cold boot. The engine refuses them.
- **AMD's own driver.** Under other Vulkan drivers (Mesa's RADV on Linux) most of the
  speedups stay off; the Linux `Makefile` is upstream's and this fork has not been tested there.
- **Heat.** Without good cooling the CPU drops to about 1 GHz under load and the card cuts
  its own power; reading slowed by up to a third in a 40-minute soak (the CPU switch
  recovers part of the writing speed).
- **One conversation at a time in the cache.** Side requests are set aside and brought back,
  but two long conversations taking turns (say, two Claude Code sessions at once) read each
  other's text again.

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
