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
set OBJS=
"%CLANGXX%" %FLAGS% -c compat/win/win_compat.cpp -o build/win_compat.o || exit /b 1
for %%s in (vk checkpoint exl3_loader model prefill inkling qwen4 vision dspark spec sampler serve main) do (
  set "OBJS=!OBJS! build/%%s.o"
  set BUILD_IT=0
  if not exist build\%%s.o set BUILD_IT=1
  if "%1"=="all" set BUILD_IT=1
  for %%n in (%*) do if "%%n"=="%%s" set BUILD_IT=1
  if "!BUILD_IT!"=="1" (
    echo   %%s
    "%CLANGXX%" %FLAGS% -include compat/win/win_compat.h -c src/%%s.cpp -o build/%%s.o || exit /b 1
  )
)
"%CLANGXX%" -g %OBJS% build/win_compat.o -o build/engine.exe %VKLIB% || exit /b 1
for %%b in (bench_attn bench_fa bench_gemm_vk bench_moe_vk bench_dispatch) do (
  if not exist build\%%b.exe (
    "%CLANGXX%" %FLAGS% -include compat/win/win_compat.h bench/%%b.cpp build/vk.o build/win_compat.o -o build/%%b.exe %VKLIB% || exit /b 1
  )
)
echo built build\engine.exe
