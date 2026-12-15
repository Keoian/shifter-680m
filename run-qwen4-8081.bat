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
rem Context capacity: 262,144 (the 8-bit cache makes it fit; it was 131,072). It costs nothing until it
rem is used (writing at 6K: 66.9 tok/s against 67.1 at 131,072). As it fills, the KV cache takes VRAM
rem from the experts and then from the prefill buffers: a 245K prompt reads at 486 tok/s (8.4 minutes)
rem and writes at 24.6 tok/s. Over a 262K text every 16K block past 131K scores better with the whole
rem context than without the first half.
if "%SHIFTER_CAPACITY%"=="" set "SHIFTER_CAPACITY=262144"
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
rem for long contexts (+12% writing at 65K). Conversation snapshots stay in memory, not on disk. 0 keeps 16 bits.
if "%ENGINE_KV8%"=="" set "ENGINE_KV8=1"
rem Sparse attention: 2 = a pool's four scores summed over 8 lanes each and one softmax rescale a pool
rem (attention -23% on a 27K read, which reads at 658 tok/s instead of 578-619; -17% a writing round);
rem 1 = the rescale alone, 0 = once a position. Perplexity over a 65K text within noise for all three.
if "%ENGINE_QSA_BATCH_SOFTMAX%"=="" set "ENGINE_QSA_BATCH_SOFTMAX=2"
if exist api-key.txt set /p SHIFTER_API_KEY=<api-key.txt
set "SHIFTER_HOST=127.0.0.1"
if not "%SHIFTER_API_KEY%"=="" set "SHIFTER_HOST=0.0.0.0"
netstat -ano | findstr /R /C:":%SHIFTER_PORT% .*LISTENING" >nul && (
  echo port %SHIFTER_PORT% already has a listener: not starting a second server
  exit /b 1
)
.venv\Scripts\python.exe serve.py --model "%SHIFTER_MODEL%" --engram "%SHIFTER_ENGRAM%" ^
  --expert-profile "%SHIFTER_PROFILE%" --capacity %SHIFTER_CAPACITY% --chunk %SHIFTER_CHUNK% --spec-k 4 --mtp-vocab 65536 ^
  --mmproj none --host %SHIFTER_HOST% --port %SHIFTER_PORT% --name qwen4-35b-a3b %*
