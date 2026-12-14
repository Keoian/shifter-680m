"""Time to first token over a multi-turn coding chat (short follow-up turns).

Usage: chat_turns.py --url http://127.0.0.1:8081 [--runs 1]
Turn 1 sends a source file, the next turns add a few hundred tokens each, the
way a coding agent sends tool output. Prints new tokens, time to first token
and the total for each turn. Same text every run (greedy, thinking off).
"""
import argparse, json, os, time, urllib.request, uuid

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8081")
ap.add_argument("--key", default=os.environ.get("BENCH_API_KEY", "none"))
ap.add_argument("--runs", type=int, default=1)
ap.add_argument("--max-tokens", type=int, default=80)
a = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "..", "..", "src", "main.cpp"), encoding="utf-8").read()


def turn(msgs):
    body = dict(model="default", messages=msgs, max_tokens=a.max_tokens, temperature=0, stream=True,
                stream_options={"include_usage": True}, chat_template_kwargs={"enable_thinking": False})
    req = urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": "Bearer " + a.key})
    t0, first, text, usage = time.time(), None, "", None
    for line in urllib.request.urlopen(req, timeout=600):
        line = line.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        d = json.loads(line[6:])
        usage = d.get("usage") or usage
        for c in d.get("choices", []):
            x = c["delta"].get("content") or c["delta"].get("reasoning_content") or ""
            if x and first is None:
                first = time.time() - t0
            text += x
    return text, first, time.time() - t0, usage


for run in range(a.runs):
    msgs = [{"role": "system", "content": "You are a coding assistant. Session %d." % run},
            {"role": "user", "content": "Here is part of a file:\n" + src[:8000] + "\nIn one sentence, what does it do?"}]
    at, tot = 8000, 0.0
    for i, n in enumerate((0, 150, 600, 1200, 2400, 300)):
        if n:
            msgs.append({"role": "user", "content": "Tool output:\n" + src[at:at + n] + "\nOne sentence: what is this?"})
            at += n
        text, first, total, u = turn(msgs)
        new = u["prompt_tokens"] - u["prompt_tokens_details"]["cached_tokens"]
        print("turn %d: %5d prompt tokens, %4d new, first token %.2f s, total %.2f s" %
              (i + 1, u["prompt_tokens"], new, first or -1, total), flush=True)
        tot += first or 0
        msgs.append({"role": "assistant", "content": text})
    print("sum of first-token times: %.2f s" % tot)
