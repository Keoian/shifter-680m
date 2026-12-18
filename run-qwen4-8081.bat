@echo off
rem Qwen4-35B-A3B on the Radeon Pro 5500M, OpenAI-compatible, port 8081.
rem Without an API key the server listens on 127.0.0.1 only. To serve the LAN,
rem put a key on one line in api-key.txt beside this file (it is not in git),
rem or set SHIFTER_API_KEY.
setlocal
cd /d "%~dp0"
if "%SHIFTER_MODEL%"=="" set "SHIFTER_MODEL=C:\git\ai\shifter-data\models\qwen4-exl3-3.17bpw"
if "%SHIFTER_ENGRAM%"=="" set "SHIFTER_ENGRAM=C:\git\ai\PolyStrata-data\models\qwen4-35b-a3b-UD-Q3_K_XL\Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf"
if "%SHIFTER_PROFILE%"=="" set "SHIFTER_PROFILE=C:\git\ai\PolyStrata-data\packs\qwen4-35b-a3b-ud-q3_k_xl\expert-profile.txt"
rem Context capacity: 393,216, the largest measured to work on this card with 4-bit values (below;
rem 425,984 runs out of VRAM partway through reading; with 8-bit values the limit is 327,680). It costs
rem nothing until it is used. As it fills, the KV cache (about 12.1 KiB a token) takes VRAM from the
rem experts and then from the prefill buffers: a 245K prompt reads at about 500 tok/s and writes at about
rem 23 tok/s; 392,704 tokens read at 318 tok/s (20.6 minutes) and write at 24.3 tok/s. With 8-bit values,
rem a picture after a 319K-token turn was answered after 44 s. Near the top, VRAM is fully used: another
rem program taking VRAM then can make such a request fail. The model itself is native to 1M tokens.
if "%SHIFTER_CAPACITY%"=="" set "SHIFTER_CAPACITY=393216"
rem Prefill chunk: 2048 reads fastest; the engine halves it by itself when the KV cache needs the VRAM.
if "%SHIFTER_CHUNK%"=="" set "SHIFTER_CHUNK=2048"
if "%SHIFTER_PORT%"=="" set "SHIFTER_PORT=8081"
set "ENGINE_GPU_DEVICE=Radeon"
rem CPU threads that compute experts which are not in VRAM, instead of the card fetching them over
rem the bus: 8-10% faster writing, same text, four busy threads while it writes. 0 turns it off.
if "%ENGINE_CPU_EXPERTS%"=="" set "ENGINE_CPU_EXPERTS=4"
rem At most this many experts a layer; the rest still crosses the bus (best with 4 threads: 3).
if "%ENGINE_CPU_MAX%"=="" set "ENGINE_CPU_MAX=3"
rem The delta net's weights rotated and stored in 6 bits instead of 8: same coding test and perplexity,
rem 240 MiB less to read a step and as much more VRAM for experts. 0 keeps 8 bits.
if "%ENGINE_DENSE6%"=="" set "ENGINE_DENSE6=1"
rem The attention cache in 8 bits a value instead of 16: same perplexity and coding test, half the VRAM
rem for long contexts (+12% writing at 65K). Prompt caches on disk keep its scales (format 2). 0 keeps 16 bits.
if "%ENGINE_KV8%"=="" set "ENGINE_KV8=1"
rem With it, the values in 4 bits (a half-float scale for each 32): the cache 17% smaller (3,102 MiB at
rem 262,144 positions instead of about 3,740), which raises the context limit from 327,680 to 393,216.
rem WikiText-2 7.607 against 7.648, the 65K text within noise through both paths, coding test 88 of 96
rem and 23 of 24, sparse attention +2%. 0 keeps the values in 8 bits.
if "%ENGINE_KV4V%"=="" set "ENGINE_KV4V=1"
rem Prompt caches for Claude Code (tools\win\claude-shifter.ps1): while a side request runs (auto
rem mode's safety check, a title), the conversation it interrupts is set aside and copied back
rem after, instead of being read again (SHIFTER_ASIDE); prompts of 4,096 tokens and up are cached
rem (smaller ones are quick to read), and up to 8 of them are kept on disk across restarts.
if "%SHIFTER_ASIDE%"=="" set "SHIFTER_ASIDE=1"
if "%SHIFTER_PIN_MIN_TOKENS%"=="" set "SHIFTER_PIN_MIN_TOKENS=4096"
if "%SHIFTER_MAX_DISK_PINS%"=="" set "SHIFTER_MAX_DISK_PINS=8"
rem Sparse attention: 2 = a pool's four scores summed over 8 lanes each and one softmax rescale a pool
rem (attention -23% on a 27K read, which reads at 658 tok/s instead of 578-619; -17% a writing round);
rem 1 = the rescale alone, 0 = once a position. Perplexity over a 65K text within noise for all three.
if "%ENGINE_QSA_BATCH_SOFTMAX%"=="" set "ENGINE_QSA_BATCH_SOFTMAX=2"
rem Pictures: the Q8_0 picture encoder. Its 889 MB stay in host memory and go to VRAM only while a
rem request's pictures are encoded, lent from the prefill's buffers (ENGINE_VISION_ELASTIC, on by
rem default): a 1024x768 picture's first token in 4.2 s instead of 11.5 s. SHIFTER_MMPROJ=none: no pictures.
if "%SHIFTER_MMPROJ%"=="" set "SHIFTER_MMPROJ=C:\git\ai\PolyStrata-data\models\qwen4-35b-a3b-UD-Q3_K_XL\mmproj-Q8_0.gguf"
if /i not "%SHIFTER_MMPROJ%"=="none" if not exist "%SHIFTER_MMPROJ%" (
  echo picture encoder not found: %SHIFTER_MMPROJ% - starting without pictures
  set "SHIFTER_MMPROJ=none"
)
rem Pictures are scaled to fit 2,040 image tokens (32x32 pixels each: 1920x1080 and its area), which
rem bounds the VRAM lent (about 1.4 GB) and the encode (about 6 s). The server's own default is 4,096.
if "%SHIFTER_IMAGE_MAX_TOKENS%"=="" set "SHIFTER_IMAGE_MAX_TOKENS=2040"
rem On by themselves on AMD's own driver (each has an =0 switch, see docs\RADEON_PRO_5500M.md): 8-bit
rem queries and keys in sparse attention while reading (ENGINE_QSA_INT8Q), half-precision queries
rem (ENGINE_QSA_DOT2Q), the pool scorers (ENGINE_QSA_SCORE_LANE, ENGINE_QSA_TILE_DOT2), few-token
rem prefill experts (ENGINE_MOE_SMALL), the CPU experts' share chosen by measured round time when the
rem CPU is throttled (ENGINE_CPU_ADAPT), the delta-net and projection kernels (ENGINE_GDN_SPLIT,
rem ENGINE_GDN_TORDER, ENGINE_GEMV_AHEAD, ENGINE_GEMV_2ROW, ENGINE_HC_ROWLANE, ENGINE_HEAD_WAVES5).
if exist api-key.txt set /p SHIFTER_API_KEY=<api-key.txt
set "SHIFTER_HOST=127.0.0.1"
if not "%SHIFTER_API_KEY%"=="" set "SHIFTER_HOST=0.0.0.0"
netstat -ano | findstr /R /C:":%SHIFTER_PORT% .*LISTENING" >nul && (
  echo port %SHIFTER_PORT% already has a listener: not starting a second server
  exit /b 1
)
.venv\Scripts\python.exe serve.py --model "%SHIFTER_MODEL%" --engram "%SHIFTER_ENGRAM%" ^
  --expert-profile "%SHIFTER_PROFILE%" --capacity %SHIFTER_CAPACITY% --chunk %SHIFTER_CHUNK% --spec-k 4 --mtp-vocab 65536 ^
  --mmproj "%SHIFTER_MMPROJ%" --image-max-tokens %SHIFTER_IMAGE_MAX_TOKENS% ^
  --host %SHIFTER_HOST% --port %SHIFTER_PORT% --name qwen4-35b-a3b %*
