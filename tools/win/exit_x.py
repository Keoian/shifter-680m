# exit_x.py [ENV=VAL ...]: close the console window (its X) in the middle of writing
import os, subprocess, sys, time, ctypes
from ctypes import wintypes
os.chdir(r"C:/git/ai/shifter-680m")
env = dict(os.environ, ENGINE_GPU_DEVICE="Radeon", **dict(a.split("=", 1) for a in sys.argv[1:]))
D = "C:/git/ai/shifter-data/"
E = "C:/git/ai/PolyStrata-data/models/qwen4-35b-a3b-UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf"
L = "build/exit_x.log"
if os.path.exists(L): os.remove(L)
cmd = r'conhost.exe cmd.exe /c "title shifterXtest& C:\git\ai\shifter-680m\build\engine.exe --model %smodels/qwen4-exl3-3.17bpw --engram %s --capacity 8192 --spec-k 4 --mtp-vocab 65536 --prefill --ids @%sbench/ids-64.txt --gen 1200 > %s 2>&1"' % (D, E, D, L.replace("/", "\\"))
p = subprocess.Popen(cmd, env=env)
read = lambda: open(L, errors="replace").read() if os.path.exists(L) else ""
t0 = time.time()
while "prefill 64 tokens" not in read() and time.time() - t0 < 120: time.sleep(0.2)
time.sleep(5)
u = ctypes.windll.user32
found = []
@ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
def cb(h, _):
    pid = wintypes.DWORD(); u.GetWindowThreadProcessId(h, ctypes.byref(pid))
    name = ctypes.create_unicode_buffer(64); u.GetClassNameW(h, name, 64)
    if name.value == "ConsoleWindowClass" and u.IsWindowVisible(h):
        title = ctypes.create_unicode_buffer(300); u.GetWindowTextW(h, title, 300); found.append((h, pid.value, title.value))
    return True
u.EnumWindows(cb, 0)
mine = [f for f in found if "shifterXtest" in f[2]]
print("window:", [(f[1], f[2][:60]) for f in mine])
if len(mine) == 1:
    t = time.time(); u.PostMessageW(mine[0][0], 0x0010, 0, 0)  # WM_CLOSE, what the X sends
    p.wait(timeout=60); time.sleep(1); print("gone after %.0f ms" % ((time.time() - t) * 1e3 - 1000))
else:
    print("no unique window; all console windows:", [f[2][:40] for f in found])
    import signal
    for _ in range(90):  # let it write to its end instead of killing it
        if p.poll() is not None: break
        time.sleep(1)
print([l for l in read().splitlines() if "leaving" in l])
