# Branches — `shifter-680m` and its upstream

**Last verified:** 2026-12-14 (live `git ls-remote` + `gh pr list`)
**Upstream:** [`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m)
**Fork:** [`milkboyinchina/shifter-680m`](https://github.com/milkboyinchina/shifter-680m)

The fork is **not** a GitHub network fork (no `parent`), so PRs to upstream are
`isCrossRepository: true` from `milkboyinchina:shifter-680m`. Upstream PR numbers are shared
across the whole upstream repository, which is why the open port PR is **#29**, not #2.

---

## 1. Upstream repo

| | |
|---|---|
| Repo | `busterwood/shifter-780m` |
| Branches | `master` only |
| `master` tip | **`27a9eda`** — upstream commit the fork is based on |
| Local remote configured? | **no** — add it if you want to compare directly: `git remote add upstream https://github.com/busterwood/shifter-780m.git && git fetch upstream` |

### Upstream PRs from this fork

| PR | State | Head branch | Base | Size | Note |
|---|---|---|---:|---:|---|
| [#29](https://github.com/busterwood/shifter-780m/pull/29) | **OPEN** | `milkboyinchina:680m-upstream-pr` @ `95f62bc` | `master` | 9 commits, 19 files, +2400/−128 | The whole RDNA2 port. Code only — no fork docs. |
| [#11](https://github.com/busterwood/shifter-780m/pull/11) | **CLOSED** 2026-12-13 | `milkboyinchina:680m-support` @ `2a1fdbe` | `master` | 3 commits, 8 files, +209/−86 | Superseded by #29; its 3 commits are contained verbatim there. |

### Upstream PRs that touch the same files (conflict watch)

These are other contributors' open PRs, not ours — they matter because a rebase or a merge of
#29 will collide with them:

| PR | State | Files | Overlap with #29 |
|---|---|---|---|
| [#25](https://github.com/busterwood/shifter-780m/pull/25) `fix/vit-submit-split` | OPEN | `src/vision.cpp`, `src/vision.hpp`, `SERVING.md` (+26/−0) | **`src/vision.cpp`** — same file as `95f62bc` ("bound ViT submissions"). Likely textual conflict; both are about keeping the ViT encoder under the `amdgpu` timeout. |
| [#10](https://github.com/busterwood/shifter-780m/pull/10) `fix-sparse-gtt-fallback` | OPEN | `src/vk.cpp`, `src/vk.hpp` | **`src/vk.cpp` / `vk.hpp`** — same files as `71fd0a1` (capability gating, `ENGINE_NO_WMMA`). Different lines, but the same small file. |

---

## 2. Fork remote (`origin` = `milkboyinchina/shifter-680m`)

Default branch: **`master`**.

| Branch | Tip | Status |
|---|---|---|
| `master` | `ee9cf2b` | published (the local branch adds unpushed docs commits, see §3) |
| `dev` | `ee9cf2b` | published, identical to `origin/master` |
| `680m-upstream-pr` | `95f62bc` | published, **PR #29 head** |
| `680m-vision-rdna2` | `d98afb1` | published, merged into `master` |
| `680m-prefill-perf` | `d79e268` | published, merged into `master` |
| `680m-support` | `2a1fdbe` | published, **PR #11 head (closed)** — kept for reference, do not delete |

`680m-prefill-rdna2` exists **locally only** (never pushed).

---

## 3. Local branches

The fork history is **linear — no merge commits.** Every branch is a pointer on one chain, and
all seven branches are contained in `master` (none is a divergent line):

```
27a9eda  ← upstream master (busterwood/shifter-780m)
   71fd0a1   rdna2: gate WMMA pipelines on cooperativeMatrix + serial prefill fallback
   34f646a   rdna2: zero-shader MTP speculative decode fallbacks
   2a1fdbe   rdna2: same per-token decode attention for Qwen3.6 spec verify      ◀ 680m-support (PR #11, closed)
   19f8207   rdna2: Wave32 dp4a/FMA Qwen4 EXL3 batched prefill fallbacks
   c00eafb   rdna2: VRAM-first allocation order on 680M                          ◀ 680m-prefill-rdna2 (local only)
   5039ed6   rdna2: dense Wave32 FP32-FMA FlashAttention (attn_fa_rdna2)
   d79e268   rdna2: sparse QSA FlashAttention + dense FA polish                  ◀ 680m-prefill-perf
   e21143c   rdna2: Wave32 FP32-FMA ViT vision fallbacks
   95f62bc   rdna2: bound ViT submissions and defer vision allocation            ◀ 680m-upstream-pr (PR #29 head)
   d98afb1   docs: add generic Radeon 680M / RDNA2 user guide                    ◀ 680m-vision-rdna2
   1fa0a4c   docs: point clone instructions at dev branch
   66f6fc6   docs: add Radeon 680M section at top of README
   b9f9ae8   docs: make the fork a 680M/RDNA2 front door
   e46ec68   results: add Pi binary-star demo
   ee9cf2b   results: add full binary-star analysis and verdict                  ◀ dev, origin/dev, origin/master
   …         unpushed docs tail (this PR-link fix, `BRANCHES.md`, and later edits)
```

| Branch | Tip | Tracks | Ahead of upstream | Behind `origin/master` | Purpose / state |
|---|---|---|---:|---:|---|
| `master` | `origin/master @ ee9cf2b` + unpushed docs commits | `origin/master` | 15 (published) | — | Default branch; fork front door + results. The local tail is docs-only — `git log --oneline origin/master..master`. |
| `dev` | `ee9cf2b` | `origin/dev` | 15 | 0 | Integration copy of `master`; the user guide's clone instructions point here. Needs a fast-forward once `master` is pushed. |
| `680m-upstream-pr` | `95f62bc` | `origin/680m-upstream-pr` | 9 | 6 | **PR #29 head.** Code only, branched from upstream `27a9eda`; never put fork docs on it. |
| `680m-vision-rdna2` | `d98afb1` | `origin/680m-vision-rdna2` | 10 | 5 | Historical: vision + user guide. Content is in `master`; branch is reference only. |
| `680m-prefill-perf` | `d79e268` | `origin/680m-prefill-perf` | 7 | 8 | Historical: FlashAttention milestone. Reference only. |
| `680m-prefill-rdna2` | `c00eafb` | — (**local only**) | 5 | 10 | Historical: M3 prefill + hang fix. Reference only; push only if you want it public. |
| `680m-support` | `2a1fdbe` | `origin/680m-support` | 3 | 12 | **PR #11 head, closed 2026-12-13.** Keep — do not delete; it is the link target in #11's history. |

"Ahead of upstream" = `git rev-list --count 27a9eda..<branch>`; "behind" is measured against the
**published** `origin/master` so the local docs tail does not make the table churn. All
`680m-*` branches are ancestors of `master`, so none of them is a divergent line of
development.

---

## 4. Rules that keep this table sane

1. **Never commit M3/`*_rdna2.comp` work onto `680m-support`** — it is PR #11's head and is
   closed; new work goes on `680m-upstream-pr`.
2. **Never put fork docs on `680m-upstream-pr`** — `README.md` rewrite,
   `README.upstream-780m.md`, `docs/shifter-680m-*.md`, the `ARCHITECTURE.md` /
   `PERFORMANCE.md` NOTE stubs and `results/` stay on `master`/`dev`. The exclusion table and
   rationale live in the tuning workspace plan (`shifter-680m-rdna2-port`, §6.8), not in this
   repository.
3. **`master` mirrors the fork's public state, not upstream.** Keeping it equal to upstream
   `27a9eda` was the original intent but is no longer true; the fork made the RDNA2 work its
   front door on purpose.
4. **Pushing needs an explicit instruction** naming the branch. This repository has no
   auto-push, no force-push, and no tag pushes.
5. **Do not delete `680m-support`** while #11 is referenced from #29's description and
   `CHANGELOG`-style notes.

---

## 5. Refresh this document

```bash
cd shifter-680m
git fetch --all --prune
git branch -vv                                   # local tips + tracking + ahead/behind
git log --oneline --graph 27a9eda..master        # ancestry (should stay linear)
git ls-remote --heads origin                     # fork branches on GitHub
git ls-remote --heads https://github.com/busterwood/shifter-780m.git   # upstream branches
gh pr list --repo busterwood/shifter-780m --state all --limit 20
```

If the numbers above stop matching, update this file in the same session — it is a snapshot,
not a live view.
