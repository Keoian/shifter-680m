#!/usr/bin/env python3
"""Reading and writing speed of an OpenAI-compatible server, measured from outside.

Works the same against shifter's serve.py, PolyStrata's server and llama-server,
so the three can be compared with one client:

  bench_serve.py --url http://127.0.0.1:8081 --doc-tokens 1024,6144,27648 --reps 3

Each request is a document of about N tokens (cut from --text, with a fresh
nonce in front so no prefix cache helps) and a short instruction. It streams
and reports
  read   prompt tokens / time to the first content token
  write  (completion tokens - 1) / time from the first to the last token
  ttft   time to the first content token, in seconds
and, with --gate-temp, waits for the GPU to cool to that temperature first.
RAM free and CPU use are sampled over the request (Windows).
"""
import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
import urllib.request
import uuid

TEMPERATURE = 0.0

HERE = os.path.dirname(os.path.abspath(__file__))


class _MemStatus(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32)] + [
        (n, ctypes.c_uint64) for n in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                                       "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]


def ram_free_gb():
    if os.name != "nt":
        return float("nan")
    st = _MemStatus()
    st.dwLength = ctypes.sizeof(st)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    return st.ullAvailPhys / 2**30


def cpu_times():
    if os.name != "nt":
        return (0, 0)
    idle, kern, user = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint64()
    ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user))
    return (idle.value, kern.value + user.value)


def gpu_temp(wait_below=0.0):
    if os.name != "nt":
        return float("nan")
    cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", os.path.join(HERE, "gputemp.ps1")]
    if wait_below:
        cmd += ["-WaitBelow", str(wait_below)]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout.strip().splitlines()
    try:
        return float(out[-1])
    except (IndexError, ValueError):
        return float("nan")


def one(url, key, model, doc, instruction, max_tokens, thinking):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": doc + "\n\n" + instruction}],
        "max_tokens": max_tokens,
        "temperature": TEMPERATURE,
        "stream": True,
        "stream_options": {"include_usage": True},
        "enable_thinking": thinking,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    idle0, busy0 = cpu_times()
    ram_min = ram_free_gb()
    t0 = time.perf_counter()
    t_first = t_last = None
    pieces, usage, text = 0, {}, ""
    with urllib.request.urlopen(req, timeout=3600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if piece:
                    now = time.perf_counter()
                    t_first = t_first or now
                    t_last = now
                    pieces += 1
                    text += piece
                    ram_min = min(ram_min, ram_free_gb())
    t_end = time.perf_counter()
    idle1, busy1 = cpu_times()
    cpu = 100.0 * (1.0 - (idle1 - idle0) / max(1, busy1 - busy0)) if busy1 > busy0 else float("nan")
    prompt = usage.get("prompt_tokens", 0)
    comp = usage.get("completion_tokens", pieces)
    ttft = (t_first or t_end) - t0
    write = (comp - 1) / (t_last - t_first) if t_first and t_last and t_last > t_first and comp > 1 else float("nan")
    return {"prompt": prompt, "completion": comp, "ttft": ttft, "read": prompt / ttft if ttft > 0 else float("nan"),
            "write": write, "wall": t_end - t0, "ram_free": ram_min, "cpu": cpu, "text": text}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8081")
    ap.add_argument("--key", default=os.environ.get("BENCH_API_KEY", "none"))
    ap.add_argument("--model", default="default")
    ap.add_argument("--text", required=True, help="text file the documents are cut from")
    ap.add_argument("--chars-per-token", type=float, default=3.2)
    ap.add_argument("--doc-tokens", default="1024,6144")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--instruction", default="Write a detailed summary of the text above, section by section.")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.0, help="sampling temperature (0 = greedy)")
    ap.add_argument("--fixed", action="store_true", help="same prompts every run (to compare settings)")
    ap.add_argument("--gate-temp", type=float, default=0.0, help="wait until the GPU is at or below this many C")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default="", help="append one JSON line per request to this file")
    args = ap.parse_args()
    global TEMPERATURE
    TEMPERATURE = args.temperature
    text = open(args.text, encoding="utf-8", errors="replace").read()
    for n in [int(x) for x in args.doc_tokens.split(",") if x]:
        rows = []
        for rep in range(args.reps):
            temp = gpu_temp(args.gate_temp) if args.gate_temp else gpu_temp()
            start = (rep * 7919) % max(1, len(text) // 4)
            # --fixed: the same tag every run, so two servers get the same prompts
            tag = ("%032x" % (0x5EED0000 + 1000 * n + rep)) if args.fixed else uuid.uuid4().hex
            doc = "[" + tag + "]\n" + text[start:start + int(n * args.chars_per_token)]
            r = one(args.url, args.key, args.model, doc, args.instruction, args.max_tokens, args.thinking)
            r.update(label=args.label, target=n, rep=rep, temp_start=temp)
            rows.append(r)
            print("%-10s %6d tok  read %7.1f tok/s  write %6.2f tok/s  ttft %7.2f s  out %4d  RAM free %5.1f GB  CPU %4.0f%%  GPU %4.1f C"
                  % (args.label, r["prompt"], r["read"], r["write"], r["ttft"], r["completion"], r["ram_free"], r["cpu"], temp),
                  flush=True)
            if args.out:
                with open(args.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps({k: v for k, v in r.items() if k != "text"}) + "\n")
        med = lambda k: sorted(x[k] for x in rows)[len(rows) // 2]
        print("%-10s %6d tok  MEDIAN read %7.1f  write %6.2f  ttft %7.2f s" % (args.label, med("prompt"), med("read"), med("write"), med("ttft")),
              flush=True)


if __name__ == "__main__":
    sys.exit(main())
