# exit_test.py [ENV=VAL ...]: Ctrl+Break in the middle of writing; does the engine leave in order?
import os, subprocess, sys, time, signal
os.chdir(r"C:/git/ai/shifter-680m")
env = dict(os.environ, ENGINE_GPU_DEVICE="Radeon", **dict(a.split("=", 1) for a in sys.argv[1:]))
D = "C:/git/ai/shifter-data/"
E = "C:/git/ai/PolyStrata-data/models/qwen4-35b-a3b-UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf"
log = open("build/exit_test.log", "w")
p = subprocess.Popen([r"C:\git\ai\shifter-680m\build\engine.exe", "--model", D + "models/qwen4-exl3-3.17bpw", "--engram", E, "--capacity", "8192", "--spec-k", "4",
    "--mtp-vocab", "65536", "--prefill", "--ids", "@" + D + "bench/ids-64.txt", "--gen", "3000"], env=env, stdout=log, stderr=log,
    creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
t0 = time.time()
while "qwen4: 40 layers" not in open("build/exit_test.log", errors="replace").read() and time.time() - t0 < 120 and p.poll() is None: time.sleep(0.2)
time.sleep(float(os.environ.get("AFTER", "6")))  # well into the writing
assert p.poll() is None, "ended before the signal"
t = time.time()
p.send_signal(signal.CTRL_BREAK_EVENT)
print("exit code", p.wait(timeout=60), "after %.0f ms" % ((time.time() - t) * 1e3))
print([l for l in open("build/exit_test.log", errors="replace").read().splitlines() if "leaving" in l or "cpu experts" in l])
