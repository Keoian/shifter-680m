@echo off
rem Windows build (clang with the MSVC ABI + Vulkan SDK). Needs VULKAN_SDK set,
rem a clang++ (CLANGXX, default: the one on PATH) and Visual Studio's libraries.
setlocal enabledelayedexpansion
cd /d "%~dp0"
if "%VCVARS%"=="" set "VCVARS=C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
call "%VCVARS%" >nul || exit /b 1
if "%CLANGXX%"=="" set "CLANGXX=clang++"
if "%VULKAN_SDK%"=="" (echo VULKAN_SDK is not set & exit /b 1)
set "FLAGS=-O2 -g -std=c++20 -march=x86-64-v3 -Wall -Wextra -Wshadow -Wno-missing-field-initializers -Wno-deprecated-declarations -D_CRT_SECURE_NO_WARNINGS -DNOMINMAX -Icompat/win -Ithird_party -I"%VULKAN_SDK%\Include""
set "VKLIB="%VULKAN_SDK%\Lib\vulkan-1.lib""
if not exist build mkdir build
rem There is no dependency tracking: objects built against different headers lay
rem the same classes out differently and the engine crashes at start. So when any
rem header differs from the last build (by content), everything is rebuilt.
set "ALLARG="
type src\*.hpp compat\win\*.h compat\win\sys\*.h 2>nul > build\headers.now
fc /b build\headers.now build\headers.last >nul 2>&1 || set "ALLARG=all"
set OBJS=
"%CLANGXX%" %FLAGS% -c compat/win/win_compat.cpp -o build/win_compat.o || exit /b 1
for %%s in (vk checkpoint exl3_loader model prefill inkling cpu_experts qwen4 vision dspark spec sampler serve main) do (
  set "OBJS=!OBJS! build/%%s.o"
  set BUILD_IT=0
  if not exist build\%%s.o set BUILD_IT=1
  if "%1"=="all" set BUILD_IT=1
  if "!ALLARG!"=="all" set BUILD_IT=1
  for %%n in (%*) do if "%%n"=="%%s" set BUILD_IT=1
  if "!BUILD_IT!"=="1" (
    echo   %%s
    "%CLANGXX%" %FLAGS% -include compat/win/win_compat.h -c src/%%s.cpp -o build/%%s.o || exit /b 1
  )
)
rem ENGINE_OUT: another name for the executable (a running server keeps build\engine.exe locked)
if "%ENGINE_OUT%"=="" set "ENGINE_OUT=build/engine.exe"
"%CLANGXX%" -g %OBJS% build/win_compat.o -o %ENGINE_OUT% %VKLIB% || exit /b 1
for %%b in (bench_attn bench_fa bench_gemm_vk bench_moe_vk bench_dispatch bench_experts bench_handoff bench_cpu_expert bench_kv8 bench_qsa bench_hc bench_hcgemm bench_submit bench_gdn bench_head) do (
  if not exist build\%%b.exe (
    "%CLANGXX%" %FLAGS% -include compat/win/win_compat.h bench/%%b.cpp build/vk.o build/cpu_experts.o build/win_compat.o -o build/%%b.exe %VKLIB% || exit /b 1
  )
)
copy /y build\headers.now build\headers.last >nul
echo built %ENGINE_OUT%
