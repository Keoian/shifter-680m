@echo off
rem run-qwen4-8081.bat with six CPU threads on the experts that are not in VRAM
rem instead of four: about 3% faster writing, two more cores busy while it writes.
set "ENGINE_CPU_EXPERTS=6"
call "%~dp0run-qwen4-8081.bat" %*
