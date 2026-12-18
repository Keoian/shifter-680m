# The coding test

A small test used throughout this work to check that speed changes did not cost the model
its coding ability: **24 Python tasks with hidden tests**, sent through the server as chat
requests. It is `tools/win/code_eval.py` in this repository. It tells builds apart only when
they differ by several tasks; it is a regression check, not a benchmark of the model.

## How it works

- **One chat request per task**, thinking off, at most 1,500 tokens. The prompt is the task's
  text followed by: *"Answer with one Python code block containing the complete solution and
  nothing else to run."*
- **Grading:** the first Python code block of the answer is written to a file with the task's
  `assert` lines after it and `print('PASS')` at the end, then run in a fresh interpreter
  (`python -I`, a temporary directory, 10 seconds). The task passes if the output ends with `PASS`.
- **Two modes:**
  - **greedy** (temperature 0): 24 answers, one per task;
  - **sampled** (temperature 0.7, `--samples 4`): 96 answers, seeds 1-4 for each task.

  Greedy shows whether the same answers come back. Sampled measures the pass rate with less
  luck: at 96 answers the pass count's noise is about ±4.
- The tasks are classic interview-style problems with exact specifications and edge cases
  (empty inputs, ties, inclusive bounds), so a near-miss in reasoning shows up as a failed assert.

## Running it

```bat
rem greedy, 24 answers
.venv\Scripts\python tools\win\code_eval.py --url http://127.0.0.1:8081 --key <API key> --label greedy --out code-eval.jsonl

rem sampled, 96 answers
.venv\Scripts\python tools\win\code_eval.py --url http://127.0.0.1:8081 --key <API key> --label sampled --temperature 0.7 --samples 4 --out code-eval.jsonl

rem one or a few tasks
.venv\Scripts\python tools\win\code_eval.py --only queens,calc --temperature 0.7 --samples 20 --key <API key>
```

It prints each task's result, then the total and the writing speed over whole requests
(tokens written / total request time, so it includes reading the prompt).

## Results

Every run recorded during this work, in order. Speeds are over whole requests; they rose with
the engine work.

| When | Build or setting | Mode | Passed | tok/s | Failed tasks |
|---|---|---|---:|---:|---|
| 13 Dec | first working port, EXL3 3.17 bpw | greedy | 23 of 24 | 32.6 | `flatten` |
| 13 Dec | EXL3 4.17 bpw (4-bit experts), for the quant choice | greedy | 20 of 24 | 25.6 | `bisect`, `calc`, `flatten`, `semver` |
| 13 Dec | PolyStrata, same model as GGUF UD-Q3_K_XL (comparison) | greedy | 23 of 24 | 29.9 | `bigmul` |
| 13 Dec | after the first tuning (expert placement, cache, guests) | greedy | 23 of 24 | 39.0 | `flatten` |
| 13 Dec | PolyStrata again, hours later | greedy | 21 of 24 | 27.7 | `flatten`, `lru`, `perms` |
| 14 Dec | sampler, one cache tick a round, segmented submit | greedy | 23 of 24 | 40.4 | `flatten` |
| 14 Dec | five drafts a step (not kept) | greedy | 22 of 24 | 41.5 | `calc`, `flatten` |
| 14 Dec | expert swaps on the copy queue | greedy | 23 of 24 | 42.0 | `flatten` |
| 14 Dec | short-prompt expert prefetch | greedy | 23 of 24 | 42.4 | `flatten` |
| 14 Dec | a prompt's last tokens through the verify step (other text at a near tie) | greedy | 22 of 24 | 44.0 | `calc`, `flatten` |
| 14 Dec | before that change | sampled x4 | 86 of 96 | 42.0 | `brackets`, `calc`, `flatten`, `semver`, `wrap` |
| 14 Dec | after that change, seeds 1-2 | sampled x2 | 42 of 48 | 43.1 | `calc`, `flatten`, `queens`, `semver`, `wrap` |
| 14 Dec | after that change, seeds 3-4 (with the row above: 84 of 96) | sampled x2 | 42 of 48 | 42.4 | `bisect`, `calc`, `flatten`, `perms`, `toposort` |
| 14 Dec | CPU experts (4 threads), live server | greedy | 21 of 24 | 49.2 | `brackets`, `flatten`, `queens` |
| 14 Dec | the same, sampled | sampled x4 | 82 of 96 | 47.7 | `bisect`, `brackets`, `calc`, `flatten`, `queens`, `semver` |
| 14 Dec | end of the day's build | greedy | 21 of 24 | 51.9 | `brackets`, `flatten`, `queens` |
| 14 Dec | delta net in 8 bits (pair with the next) | sampled x4 | 86 of 96 | 47.3 | `brackets`, `calc`, `flatten`, `queens`, `toposort` |
| 14 Dec | delta net in 8 bits | greedy | 21 of 24 | 45.1 | `brackets`, `flatten`, `queens` |
| 14 Dec | delta net in 6 bits, rotated (kept) | sampled x4 | 84 of 96 | 45.5 | `calc`, `flatten`, `queens`, `semver`, `toposort`, `weekday` |
| 14 Dec | delta net in 6 bits, rotated | greedy | 21 of 24 | 44.8 | `calc`, `flatten`, `queens` |
| 14 Dec | 8-bit KV cache (kept) | sampled x4 | 84 of 96 | 47.9 | `brackets`, `calc`, `csv`, `flatten`, `queens` |
| 14 Dec | 8-bit KV cache | greedy | 22 of 24 | 46.3 | `flatten`, `queens` |
| 15 Dec | live server after the night's changes (sparse attention mode 2, HC a row a lane, 262K) | sampled x4 | 86 of 96 | 45.7 | `calc`, `csv`, `flatten`, `queens`, `semver`, `toposort` |
| 15 Dec | the same | greedy | 22 of 24 | 45.1 | `calc`, `flatten` |
| 15 Dec | live server with all of that day's changes (cf9e713) | sampled x4 | 90 of 96 | 49.1 | `calc`, `csv`, `flatten`, `queens` |
| 15 Dec | the same | greedy | 23 of 24 | 46.5 | `flatten` |
| 17 Dec | 8-bit keys, 4-bit values in the KV cache (kept) | sampled x4 | 88 of 96 | 46.6 | `calc`, `flatten`, `queens`, `semver`, `toposort` |
| 17 Dec | the same | greedy | 23 of 24 | 45.6 | `flatten` |

What the runs showed:

- **3.17 bpw against 4.17 bpw:** 23 against 20 of 24, so the larger quant bought nothing here
  (and was a third slower).
- **PolyStrata on the same model** scored 23 and then 21 of 24 on two runs hours apart: the
  spread of one greedy run is about two tasks.
- **No engine change measurably cost coding ability.** Sampled scores stayed between 82 and
  90 of 96 across every build. The 15 December build scored the best (90 of 96 sampled, 23 of
  24 greedy); with 4-bit values in the KV cache, 88 of 96 and 23 of 24.
- **The delta net in 6 bits** (84 of 96 against 86 with 8 bits) and **the 8-bit KV cache**
  (84 of 96) were both kept: within the noise of ±4.
- **Five drafts a step** scored 22 instead of 23, failing `calc` as well; that was one of the
  reasons depth 4 stayed.

## Which tasks are hard

Pass rate of each task over all 864 sampled answers above (temperature 0.7), hardest first:

| Task | Passed (sampled) | Rate | Failures in all runs, by error |
|---|---:|---:|---|
| `flatten` | 9 of 36 | 25% | AssertionError (44) |
| `calc` | 18 of 36 | 50% | AssertionError (18), UnboundLocalError (3) |
| `queens` | 19 of 36 | 53% | AssertionError (16), TypeError (6) |
| `semver` | 28 of 36 | 78% | ValueError (9) |
| `toposort` | 28 of 36 | 78% | TypeError (7), AssertionError (1) |
| `brackets` | 31 of 36 | 86% | AssertionError (8) |
| `csv` | 31 of 36 | 86% | AssertionError (5) |
| `bisect` | 34 of 36 | 94% | AssertionError (3) |
| `wrap` | 34 of 36 | 94% | AssertionError (2) |
| `perms` | 35 of 36 | 97% | IndexError (2) |
| `weekday` | 35 of 36 | 97% | AssertionError (1) |
| `base` | 36 of 36 | 100% |  |
| `bigmul` | 36 of 36 | 100% | AssertionError (1) |
| `dijkstra` | 36 of 36 | 100% |  |
| `edit` | 36 of 36 | 100% |  |
| `json_pointer` | 36 of 36 | 100% |  |
| `lcs` | 36 of 36 | 100% |  |
| `lru` | 36 of 36 | 100% | TypeError (1) |
| `merge_intervals` | 36 of 36 | 100% |  |
| `rate` | 36 of 36 | 100% |  |
| `rle` | 36 of 36 | 100% |  |
| `roman` | 36 of 36 | 100% |  |
| `spiral` | 36 of 36 | 100% |  |
| `trie` | 36 of 36 | 100% |  |

- **`flatten`** failed every greedy run, PolyStrata's included, and passes about a quarter of
  sampled answers (always on a failed assert): a limit of the model on this task, not of the
  engine.
- **`queens`, `calc` and `semver`** fail some of the time. A greedy run's score moves by one
  or two tasks depending on which of these land.

## The `queens` investigation

At one point a build used a different (but equally valid) order of multiplying the scales in
the expert kernels. Perplexity did not move (-0.0003 +/- 0.0030 nats a token), but `queens`,
sampled 80 times, passed 34 times instead of 46 (p = 0.06). Whether that was chance cannot be
known; the original order was restored, and with it the original answers, one for one. With the
small kernels' original rounding `queens` passes 47 of 80, with the current one 46 of 80: it
is a task the model gets right a little more than half the time, so a single greedy answer
says little about a build. This is why the expert kernel, the CPU experts' finish and the
portable decode kernel must produce the same bits (`bench_experts` checks this).

## The tasks

The exact text and tests, as in `tools/win/code_eval.py`.

### 1. `merge_intervals`

Write `merge_intervals(intervals)` that merges overlapping or touching closed intervals given as a list of [start, end] lists and returns them sorted by start.

```python
assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]
assert merge_intervals([[1,4],[4,5]]) == [[1,5]]
assert merge_intervals([]) == []
assert merge_intervals([[5,7],[1,2],[2,3]]) == [[1,3],[5,7]]
```

### 2. `lru`

Write a class `LRUCache(capacity)` with `get(key)` returning the value or -1 and `put(key, value)`; both count as use, and `put` evicts the least recently used key when over capacity.

```python
c = LRUCache(2); c.put(1,1); c.put(2,2)
assert c.get(1) == 1
c.put(3,3)
assert c.get(2) == -1
c.put(4,4)
assert c.get(1) == -1 and c.get(3) == 3 and c.get(4) == 4
c.put(3,30)
assert c.get(3) == 30
```

### 3. `calc`

Write `evaluate(expr)` that evaluates a string with non-negative integers, + - * /, unary minus and parentheses, with the usual precedence; / is true division. Do not use eval or exec.

```python
assert evaluate('1 + 2 * 3') == 7
assert evaluate('(1 + 2) * 3') == 9
assert evaluate('-4 + 10 / 4') == -1.5
assert evaluate('2 * (3 + (4 - 1)) * 2') == 24
assert evaluate('-(2 + 3) * -2') == 10
```

### 4. `toposort`

Write `topo_sort(n, edges)` for nodes 0..n-1 and directed edges (a, b) meaning a before b. Return the lexicographically smallest valid order as a list, or None if there is a cycle.

```python
assert topo_sort(4, [(1,0),(2,0),(3,1),(3,2)]) == [3,1,2,0]
assert topo_sort(3, [(0,1),(1,2),(2,0)]) is None
assert topo_sort(3, []) == [0,1,2]
assert topo_sort(5, [(4,0),(0,2),(3,2)]) == [1,3,4,0,2]
```

### 5. `roman`

Write `to_roman(n)` for 1 <= n <= 3999 and `from_roman(s)` as its inverse.

```python
assert to_roman(1994) == 'MCMXCIV'
assert to_roman(3999) == 'MMMCMXCIX'
assert to_roman(4) == 'IV'
assert all(from_roman(to_roman(i)) == i for i in range(1, 4000))
```

### 6. `lcs`

Write `lcs(a, b)` returning one longest common subsequence of two strings; when several exist return the one that comes first when preferring earlier characters of `a`.

```python
assert len(lcs('AGGTAB', 'GXTXAYB')) == 4
r = lcs('ABCBDAB', 'BDCABA')
assert len(r) == 4
def sub(x, y):
    it = iter(y)
    return all(c in it for c in x)
assert sub(r, 'ABCBDAB') and sub(r, 'BDCABA')
assert lcs('', 'abc') == ''
assert lcs('abc', 'abc') == 'abc'
```

### 7. `base`

Write `convert_base(s, src, dst)` converting the string `s` (digits 0-9 then lowercase a-z, optional leading '-') from base `src` to base `dst`, both between 2 and 36. No leading zeros in the result.

```python
assert convert_base('ff', 16, 2) == '11111111'
assert convert_base('-101', 2, 10) == '-5'
assert convert_base('0', 10, 7) == '0'
assert convert_base('zz', 36, 10) == '1295'
assert convert_base(convert_base('123456789012345678901234567890', 10, 36), 36, 10) == '123456789012345678901234567890'
```

### 8. `spiral`

Write `spiral(matrix)` returning the elements of a rectangular list of lists in clockwise spiral order starting at the top left.

```python
assert spiral([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4,5]
assert spiral([[1,2,3,4],[5,6,7,8],[9,10,11,12]]) == [1,2,3,4,8,12,11,10,9,5,6,7]
assert spiral([]) == []
assert spiral([[1],[2],[3]]) == [1,2,3]
```

### 9. `csv`

Write `parse_csv_line(line)` splitting one CSV line into a list of fields: comma separated, fields may be wrapped in double quotes, a doubled quote inside a quoted field is a literal quote, and commas inside quotes do not split. Do not use the csv module.

```python
assert parse_csv_line('a,b,c') == ['a','b','c']
assert parse_csv_line('"a,b",c') == ['a,b','c']
assert parse_csv_line('"he said ""hi""",,x') == ['he said "hi"','','x']
assert parse_csv_line('') == ['']
assert parse_csv_line('a,') == ['a','']
```

### 10. `rle`

Write `rle_encode(s)` turning runs into count+char with the count omitted for single characters (e.g. 'aaabcc' -> '3ab2c'), and `rle_decode(s)` as its inverse. The input of encode has no digits.

```python
assert rle_encode('aaabcc') == '3ab2c'
assert rle_decode('3ab2c') == 'aaabcc'
assert rle_encode('') == ''
assert rle_decode(rle_encode('x' * 123 + 'yz')) == 'x' * 123 + 'yz'
assert rle_encode('abc') == 'abc'
```

### 11. `bisect`

Write `search_range(nums, target)` returning [first, last] index of `target` in a sorted list, or [-1, -1], in O(log n). Do not use the bisect module.

```python
assert search_range([5,7,7,8,8,10], 8) == [3,4]
assert search_range([5,7,7,8,8,10], 6) == [-1,-1]
assert search_range([], 0) == [-1,-1]
assert search_range([2,2,2], 2) == [0,2]
assert search_range([1], 1) == [0,0]
```

### 12. `dijkstra`

Write `shortest_paths(n, edges, src)` for an undirected weighted graph with nodes 0..n-1 and edges (u, v, w) with w >= 0. Return a list of distances from `src`, with float('inf') for unreachable nodes.

```python
inf = float('inf')
assert shortest_paths(5, [(0,1,4),(0,2,1),(2,1,2),(1,3,1),(2,3,5)], 0) == [0,3,1,4,inf]
assert shortest_paths(1, [], 0) == [0]
assert shortest_paths(3, [(0,1,0),(1,2,0)], 2) == [0,0,0]
```

### 13. `trie`

Write a class `Trie` with `insert(word)` and `complete(prefix, k)` returning up to `k` inserted words with that prefix in alphabetical order.

```python
t = Trie()
for w in ['car','card','care','cat','dog','do']: t.insert(w)
assert t.complete('car', 10) == ['car','card','care']
assert t.complete('ca', 2) == ['car','card']
assert t.complete('x', 3) == []
assert t.complete('', 2) == ['car','card']
assert t.complete('do', 5) == ['do','dog']
```

### 14. `queens`

Write `count_queens(n)` returning the number of ways to place n non-attacking queens on an n x n board.

```python
assert [count_queens(i) for i in range(1, 9)] == [1,0,0,2,10,4,40,92]
```

### 15. `json_pointer`

Write `resolve(doc, pointer)` implementing RFC 6901 JSON Pointer on nested dicts and lists: '' is the whole document, tokens are separated by '/', '~1' means '/' and '~0' means '~', list indexes are decimal. Raise KeyError when the path does not exist.

```python
d = {'a': {'b/c': [10, {'~x': 5}]}, '': 7}
assert resolve(d, '') is d
assert resolve(d, '/a/b~1c/0') == 10
assert resolve(d, '/a/b~1c/1/~0x') == 5
assert resolve(d, '/') == 7
try:
    resolve(d, '/a/z'); raise AssertionError
except KeyError:
    pass
try:
    resolve(d, '/a/b~1c/9'); raise AssertionError
except KeyError:
    pass
```

### 16. `bigmul`

Write `multiply(a, b)` multiplying two non-negative integers given as decimal strings and returning a decimal string, without converting the whole strings to int.

```python
assert multiply('123', '456') == '56088'
assert multiply('0', '99999') == '0'
assert multiply('99999999999999999999', '99999999999999999999') == str(99999999999999999999 ** 2)
assert multiply('1', '1') == '1'
```

### 17. `weekday`

Write `weekday(year, month, day)` returning the English weekday name for a Gregorian date, without importing datetime or calendar.

```python
assert weekday(2024, 2, 29) == 'Thursday'
assert weekday(2000, 1, 1) == 'Saturday'
assert weekday(1900, 3, 1) == 'Thursday'
assert weekday(2026, 12, 13) == 'Sunday'
assert weekday(1970, 1, 1) == 'Thursday'
```

### 18. `brackets`

Write `first_unbalanced(s)` for a string containing ()[]{} and other characters: return -1 if the brackets are balanced, else the index of the first bracket that makes it unbalanced (an unexpected closer, or the earliest opener that is never closed).

```python
assert first_unbalanced('a(b[c]{d})') == -1
assert first_unbalanced('(]') == 1
assert first_unbalanced('((a)') == 0
assert first_unbalanced('') == -1
assert first_unbalanced('x)') == 1
assert first_unbalanced('{[()]') == 0
assert first_unbalanced('()(') == 2
```

### 19. `wrap`

Write `wrap(text, width)` that greedily wraps words separated by spaces into lines of at most `width` characters and returns the list of lines. A word longer than `width` is split into pieces of `width` characters.

```python
assert wrap('the quick brown fox', 10) == ['the quick', 'brown fox']
assert wrap('', 5) == []
assert wrap('abcdefghij', 4) == ['abcd', 'efgh', 'ij']
assert wrap('a bb ccc dddd', 4) == ['a bb', 'ccc', 'dddd']
assert wrap('hi abcdefg', 5) == ['hi', 'abcde', 'fg']
```

### 20. `edit`

Write `edit_distance(a, b)` returning the Levenshtein distance between two strings.

```python
assert edit_distance('kitten', 'sitting') == 3
assert edit_distance('', 'abc') == 3
assert edit_distance('flaw', 'lawn') == 2
assert edit_distance('same', 'same') == 0
assert edit_distance('intention', 'execution') == 5
```

### 21. `perms`

Write `next_permutation(nums)` returning a new list with the next lexicographic permutation of the list, or the sorted list when the input is the last permutation.

```python
assert next_permutation([1,2,3]) == [1,3,2]
assert next_permutation([3,2,1]) == [1,2,3]
assert next_permutation([1,1,5]) == [1,5,1]
assert next_permutation([1,3,2]) == [2,1,3]
assert next_permutation([]) == []
```

### 22. `rate`

Write a class `RateLimiter(max_calls, period)` with `allow(now)` returning True and recording the call when fewer than `max_calls` calls were allowed in the window (now - period, now], else False. `now` is a non-decreasing number.

```python
r = RateLimiter(2, 10)
assert r.allow(0) and r.allow(1)
assert not r.allow(5)
assert not r.allow(9.9)
assert r.allow(10)
assert not r.allow(10.5)
assert r.allow(11)
assert not r.allow(12)
```

### 23. `flatten`

Write `flatten(obj, sep='.')` turning nested dicts and lists into a flat dict whose keys join the path with `sep` (list indexes as numbers); empty dicts and lists are kept as values.

```python
assert flatten({'a': {'b': 1, 'c': [2, {'d': 3}]}, 'e': []}) == {'a.b': 1, 'a.c.0': 2, 'a.c.1.d': 3, 'e': []}
assert flatten({}) == {}
assert flatten({'x': {'y': {}}}, sep='/') == {'x/y': {}}
assert flatten({'k': [[1, 2], [3]]}) == {'k.0.0': 1, 'k.0.1': 2, 'k.1.0': 3}
```

### 24. `semver`

Write `compare_versions(a, b)` returning -1, 0 or 1 for semantic versions like '1.2.3', '1.2.3-alpha.1' or '1.0.0+build': compare major, minor, patch numerically; a version with a pre-release is lower than the same version without; pre-release identifiers compare numerically when both are numbers, numbers are lower than text, text compares as ASCII, and a shorter list of equal identifiers is lower; build metadata is ignored.

```python
assert compare_versions('1.0.0', '2.0.0') == -1
assert compare_versions('1.0.0-alpha', '1.0.0') == -1
assert compare_versions('1.0.0-alpha.1', '1.0.0-alpha') == 1
assert compare_versions('1.0.0-alpha.10', '1.0.0-alpha.2') == 1
assert compare_versions('1.0.0-1', '1.0.0-alpha') == -1
assert compare_versions('1.0.0+a', '1.0.0+b') == 0
assert compare_versions('1.10.0', '1.9.9') == 1
assert compare_versions('1.0.0-rc.1', '1.0.0-beta.11') == 1
```

