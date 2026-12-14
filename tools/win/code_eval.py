#!/usr/bin/env python3
"""A small coding test for comparing quants: 24 Python tasks with hidden tests.

  code_eval.py --url http://127.0.0.1:8081 --key KEY [--label 3.17bpw] [--out results.jsonl]

Each task is one chat request (temperature 0, thinking off unless --thinking).
The first Python code block of the answer is run against the task's asserts in a
fresh interpreter (python -I, temporary directory, 10 s limit). Prints the tasks
passed and the writing speed. The tests only tell quants apart when they differ
by a few tasks; it is not a benchmark of the model.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

TASKS = [
    ("merge_intervals", "Write `merge_intervals(intervals)` that merges overlapping or touching closed intervals given as a list of [start, end] lists and returns them sorted by start.",
     "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]]) == [[1,5]]\nassert merge_intervals([]) == []\nassert merge_intervals([[5,7],[1,2],[2,3]]) == [[1,3],[5,7]]"),
    ("lru", "Write a class `LRUCache(capacity)` with `get(key)` returning the value or -1 and `put(key, value)`; both count as use, and `put` evicts the least recently used key when over capacity.",
     "c = LRUCache(2); c.put(1,1); c.put(2,2)\nassert c.get(1) == 1\nc.put(3,3)\nassert c.get(2) == -1\nc.put(4,4)\nassert c.get(1) == -1 and c.get(3) == 3 and c.get(4) == 4\nc.put(3,30)\nassert c.get(3) == 30"),
    ("calc", "Write `evaluate(expr)` that evaluates a string with non-negative integers, + - * /, unary minus and parentheses, with the usual precedence; / is true division. Do not use eval or exec.",
     "assert evaluate('1 + 2 * 3') == 7\nassert evaluate('(1 + 2) * 3') == 9\nassert evaluate('-4 + 10 / 4') == -1.5\nassert evaluate('2 * (3 + (4 - 1)) * 2') == 24\nassert evaluate('-(2 + 3) * -2') == 10"),
    ("toposort", "Write `topo_sort(n, edges)` for nodes 0..n-1 and directed edges (a, b) meaning a before b. Return the lexicographically smallest valid order as a list, or None if there is a cycle.",
     "assert topo_sort(4, [(1,0),(2,0),(3,1),(3,2)]) == [3,1,2,0]\nassert topo_sort(3, [(0,1),(1,2),(2,0)]) is None\nassert topo_sort(3, []) == [0,1,2]\nassert topo_sort(5, [(4,0),(0,2),(3,2)]) == [1,3,4,0,2]"),
    ("roman", "Write `to_roman(n)` for 1 <= n <= 3999 and `from_roman(s)` as its inverse.",
     "assert to_roman(1994) == 'MCMXCIV'\nassert to_roman(3999) == 'MMMCMXCIX'\nassert to_roman(4) == 'IV'\nassert all(from_roman(to_roman(i)) == i for i in range(1, 4000))"),
    ("lcs", "Write `lcs(a, b)` returning one longest common subsequence of two strings; when several exist return the one that comes first when preferring earlier characters of `a`.",
     "assert len(lcs('AGGTAB', 'GXTXAYB')) == 4\nr = lcs('ABCBDAB', 'BDCABA')\nassert len(r) == 4\ndef sub(x, y):\n    it = iter(y)\n    return all(c in it for c in x)\nassert sub(r, 'ABCBDAB') and sub(r, 'BDCABA')\nassert lcs('', 'abc') == ''\nassert lcs('abc', 'abc') == 'abc'"),
    ("base", "Write `convert_base(s, src, dst)` converting the string `s` (digits 0-9 then lowercase a-z, optional leading '-') from base `src` to base `dst`, both between 2 and 36. No leading zeros in the result.",
     "assert convert_base('ff', 16, 2) == '11111111'\nassert convert_base('-101', 2, 10) == '-5'\nassert convert_base('0', 10, 7) == '0'\nassert convert_base('zz', 36, 10) == '1295'\nassert convert_base(convert_base('123456789012345678901234567890', 10, 36), 36, 10) == '123456789012345678901234567890'"),
    ("spiral", "Write `spiral(matrix)` returning the elements of a rectangular list of lists in clockwise spiral order starting at the top left.",
     "assert spiral([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4,5]\nassert spiral([[1,2,3,4],[5,6,7,8],[9,10,11,12]]) == [1,2,3,4,8,12,11,10,9,5,6,7]\nassert spiral([]) == []\nassert spiral([[1],[2],[3]]) == [1,2,3]"),
    ("csv", "Write `parse_csv_line(line)` splitting one CSV line into a list of fields: comma separated, fields may be wrapped in double quotes, a doubled quote inside a quoted field is a literal quote, and commas inside quotes do not split. Do not use the csv module.",
     "assert parse_csv_line('a,b,c') == ['a','b','c']\nassert parse_csv_line('\"a,b\",c') == ['a,b','c']\nassert parse_csv_line('\"he said \"\"hi\"\"\",,x') == ['he said \"hi\"','','x']\nassert parse_csv_line('') == ['']\nassert parse_csv_line('a,') == ['a','']"),
    ("rle", "Write `rle_encode(s)` turning runs into count+char with the count omitted for single characters (e.g. 'aaabcc' -> '3ab2c'), and `rle_decode(s)` as its inverse. The input of encode has no digits.",
     "assert rle_encode('aaabcc') == '3ab2c'\nassert rle_decode('3ab2c') == 'aaabcc'\nassert rle_encode('') == ''\nassert rle_decode(rle_encode('x' * 123 + 'yz')) == 'x' * 123 + 'yz'\nassert rle_encode('abc') == 'abc'"),
    ("bisect", "Write `search_range(nums, target)` returning [first, last] index of `target` in a sorted list, or [-1, -1], in O(log n). Do not use the bisect module.",
     "assert search_range([5,7,7,8,8,10], 8) == [3,4]\nassert search_range([5,7,7,8,8,10], 6) == [-1,-1]\nassert search_range([], 0) == [-1,-1]\nassert search_range([2,2,2], 2) == [0,2]\nassert search_range([1], 1) == [0,0]"),
    ("dijkstra", "Write `shortest_paths(n, edges, src)` for an undirected weighted graph with nodes 0..n-1 and edges (u, v, w) with w >= 0. Return a list of distances from `src`, with float('inf') for unreachable nodes.",
     "inf = float('inf')\nassert shortest_paths(5, [(0,1,4),(0,2,1),(2,1,2),(1,3,1),(2,3,5)], 0) == [0,3,1,4,inf]\nassert shortest_paths(1, [], 0) == [0]\nassert shortest_paths(3, [(0,1,0),(1,2,0)], 2) == [0,0,0]"),
    ("trie", "Write a class `Trie` with `insert(word)` and `complete(prefix, k)` returning up to `k` inserted words with that prefix in alphabetical order.",
     "t = Trie()\nfor w in ['car','card','care','cat','dog','do']: t.insert(w)\nassert t.complete('car', 10) == ['car','card','care']\nassert t.complete('ca', 2) == ['car','card']\nassert t.complete('x', 3) == []\nassert t.complete('', 2) == ['car','card']\nassert t.complete('do', 5) == ['do','dog']"),
    ("queens", "Write `count_queens(n)` returning the number of ways to place n non-attacking queens on an n x n board.",
     "assert [count_queens(i) for i in range(1, 9)] == [1,0,0,2,10,4,40,92]"),
    ("json_pointer", "Write `resolve(doc, pointer)` implementing RFC 6901 JSON Pointer on nested dicts and lists: '' is the whole document, tokens are separated by '/', '~1' means '/' and '~0' means '~', list indexes are decimal. Raise KeyError when the path does not exist.",
     "d = {'a': {'b/c': [10, {'~x': 5}]}, '': 7}\nassert resolve(d, '') is d\nassert resolve(d, '/a/b~1c/0') == 10\nassert resolve(d, '/a/b~1c/1/~0x') == 5\nassert resolve(d, '/') == 7\ntry:\n    resolve(d, '/a/z'); raise AssertionError\nexcept KeyError:\n    pass\ntry:\n    resolve(d, '/a/b~1c/9'); raise AssertionError\nexcept KeyError:\n    pass"),
    ("bigmul", "Write `multiply(a, b)` multiplying two non-negative integers given as decimal strings and returning a decimal string, without converting the whole strings to int.",
     "assert multiply('123', '456') == '56088'\nassert multiply('0', '99999') == '0'\nassert multiply('99999999999999999999', '99999999999999999999') == str(99999999999999999999 ** 2)\nassert multiply('1', '1') == '1'"),
    ("weekday", "Write `weekday(year, month, day)` returning the English weekday name for a Gregorian date, without importing datetime or calendar.",
     "assert weekday(2024, 2, 29) == 'Thursday'\nassert weekday(2000, 1, 1) == 'Saturday'\nassert weekday(1900, 3, 1) == 'Thursday'\nassert weekday(2026, 12, 13) == 'Sunday'\nassert weekday(1970, 1, 1) == 'Thursday'"),
    ("brackets", "Write `first_unbalanced(s)` for a string containing ()[]{} and other characters: return -1 if the brackets are balanced, else the index of the first bracket that makes it unbalanced (an unexpected closer, or the earliest opener that is never closed).",
     "assert first_unbalanced('a(b[c]{d})') == -1\nassert first_unbalanced('(]') == 1\nassert first_unbalanced('((a)') == 0\nassert first_unbalanced('') == -1\nassert first_unbalanced('x)') == 1\nassert first_unbalanced('{[()]') == 0\nassert first_unbalanced('()(') == 2"),
    ("wrap", "Write `wrap(text, width)` that greedily wraps words separated by spaces into lines of at most `width` characters and returns the list of lines. A word longer than `width` is split into pieces of `width` characters.",
     "assert wrap('the quick brown fox', 10) == ['the quick', 'brown fox']\nassert wrap('', 5) == []\nassert wrap('abcdefghij', 4) == ['abcd', 'efgh', 'ij']\nassert wrap('a bb ccc dddd', 4) == ['a bb', 'ccc', 'dddd']\nassert wrap('hi abcdefg', 5) == ['hi', 'abcde', 'fg']"),
    ("edit", "Write `edit_distance(a, b)` returning the Levenshtein distance between two strings.",
     "assert edit_distance('kitten', 'sitting') == 3\nassert edit_distance('', 'abc') == 3\nassert edit_distance('flaw', 'lawn') == 2\nassert edit_distance('same', 'same') == 0\nassert edit_distance('intention', 'execution') == 5"),
    ("perms", "Write `next_permutation(nums)` returning a new list with the next lexicographic permutation of the list, or the sorted list when the input is the last permutation.",
     "assert next_permutation([1,2,3]) == [1,3,2]\nassert next_permutation([3,2,1]) == [1,2,3]\nassert next_permutation([1,1,5]) == [1,5,1]\nassert next_permutation([1,3,2]) == [2,1,3]\nassert next_permutation([]) == []"),
    ("rate", "Write a class `RateLimiter(max_calls, period)` with `allow(now)` returning True and recording the call when fewer than `max_calls` calls were allowed in the window (now - period, now], else False. `now` is a non-decreasing number.",
     "r = RateLimiter(2, 10)\nassert r.allow(0) and r.allow(1)\nassert not r.allow(5)\nassert not r.allow(9.9)\nassert r.allow(10)\nassert not r.allow(10.5)\nassert r.allow(11)\nassert not r.allow(12)"),
    ("flatten", "Write `flatten(obj, sep='.')` turning nested dicts and lists into a flat dict whose keys join the path with `sep` (list indexes as numbers); empty dicts and lists are kept as values.",
     "assert flatten({'a': {'b': 1, 'c': [2, {'d': 3}]}, 'e': []}) == {'a.b': 1, 'a.c.0': 2, 'a.c.1.d': 3, 'e': []}\nassert flatten({}) == {}\nassert flatten({'x': {'y': {}}}, sep='/') == {'x/y': {}}\nassert flatten({'k': [[1, 2], [3]]}) == {'k.0.0': 1, 'k.0.1': 2, 'k.1.0': 3}"),
    ("semver", "Write `compare_versions(a, b)` returning -1, 0 or 1 for semantic versions like '1.2.3', '1.2.3-alpha.1' or '1.0.0+build': compare major, minor, patch numerically; a version with a pre-release is lower than the same version without; pre-release identifiers compare numerically when both are numbers, numbers are lower than text, text compares as ASCII, and a shorter list of equal identifiers is lower; build metadata is ignored.",
     "assert compare_versions('1.0.0', '2.0.0') == -1\nassert compare_versions('1.0.0-alpha', '1.0.0') == -1\nassert compare_versions('1.0.0-alpha.1', '1.0.0-alpha') == 1\nassert compare_versions('1.0.0-alpha.10', '1.0.0-alpha.2') == 1\nassert compare_versions('1.0.0-1', '1.0.0-alpha') == -1\nassert compare_versions('1.0.0+a', '1.0.0+b') == 0\nassert compare_versions('1.10.0', '1.9.9') == 1\nassert compare_versions('1.0.0-rc.1', '1.0.0-beta.11') == 1"),
]


def ask(url, key, prompt, max_tokens, thinking, temperature=0.0, seed=None):
    body = {"model": "default", "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": temperature, "enable_thinking": thinking, "chat_template_kwargs": {"enable_thinking": thinking}}
    if seed is not None:
        body["seed"] = seed
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1800) as resp:
        out = json.loads(resp.read())
    dt = time.perf_counter() - t0
    return out["choices"][0]["message"].get("content") or "", out.get("usage", {}), dt


def run_code(code, tests):
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "t.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(code + "\n\n" + tests + "\nprint('PASS')\n")
        try:
            r = subprocess.run([sys.executable, "-I", path], cwd=d, capture_output=True, text=True, timeout=10)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        return r.stdout.strip().endswith("PASS"), (r.stderr.strip().splitlines() or [""])[-1][:120]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8081")
    ap.add_argument("--key", default=os.environ.get("BENCH_API_KEY", "none"))
    ap.add_argument("--label", default="")
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--first-seed", type=int, default=1)
    ap.add_argument("--only", default="", help="comma-separated task names (default: all)")
    ap.add_argument("--samples", type=int, default=1, help="answers a task, with seeds 1, 2, ... (needs --temperature)")
    args = ap.parse_args()
    only = [t for t in args.only.split(",") if t]
    tasks = [t for t in TASKS if not only or t[0] in only]
    passed, toks, secs, rows = 0, 0, 0.0, []
    for sample in range(args.samples):
      for name, task, tests in tasks:
          prompt = task + "\n\nAnswer with one Python code block containing the complete solution and nothing else to run."
          text, usage, dt = ask(args.url, args.key, prompt, args.max_tokens, args.thinking, args.temperature,
                              sample + args.first_seed if args.temperature > 0 else None)
          m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
          ok, why = run_code(m.group(1), tests) if m else (False, "no code block")
          passed += ok
          toks += usage.get("completion_tokens", 0)
          secs += dt
          rows.append({"task": name, "pass": bool(ok), "why": why, "tokens": usage.get("completion_tokens", 0), "seconds": dt})
          print("%-14s %s  %4d tok %6.1f s  %s" % (name, "pass" if ok else "FAIL", usage.get("completion_tokens", 0), dt, "" if ok else why), flush=True)
    print("%s: %d of %d passed, %d tokens in %.0f s (%.1f tok/s over whole requests)"
          % (args.label or "result", passed, len(tasks) * args.samples, toks, secs, toks / secs if secs else 0))
    if args.out:
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps({"label": args.label, "passed": passed, "of": len(tasks) * args.samples, "tokens": toks, "seconds": secs, "tasks": rows}) + "\n")


if __name__ == "__main__":
    sys.exit(main())
