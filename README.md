# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun live](https://make.fun/badge/live/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun bounty](https://make.fun/badge/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun prize](https://make.fun/badge/prize/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for make.fun competition `u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`
($500 escrowed, 15 paid places). Python 3.13, stdlib only, deterministic.

## What it does

For each snapshot it ranks the eligible games (visits < 25,000) most likely to
reach 100,000 total visits within 30 days, and writes `{"ranked": [...]}` (at
most 10 ids) for every `*.in` file it finds.

## Method

1. **Robust log-linear trend** per game over the 14 daily visit counts,
   iteratively dropping one-day spikes (residual > 1.0, up to 4 rounds).
   Spike games essentially never break out in the practice data, so a hard
   spike veto (max residual > 1.0, max/median jump > e^2.5, or one-day log
   jump > 1.2) floors their probability at 0.002.
2. **Two logistic models** (established games, age >= 8 days, vs new launches)
   on projected 30-day visits vs visits still needed, slope, favorites share,
   session length, spike residual and launch level/history. New-launch slopes
   are shrunk by `hist / (hist + 8)`.
3. **15-NN re-rank**: the logistic top 40 are re-scored by a distance-weighted
   vote over the 2,325 eligible games from the 12 public practice weeks
   (embedded in `main.py` as `TRAIN_DATA`).
4. **Pick count** maximises the exact expected checker score under the
   Poisson-binomial breakout-count distribution (probabilities scaled by 0.7).
5. **Week-strength gate**: on full-size snapshots (>= 100 eligible games), if
   platform drift (last 7 days vs first 7 days over all games) < 1.075 and
   the share of established games growing < 0.10, the answer is an empty list
   — the signature of a nothing-broke-out week.

## I/O

Honours `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` (the process driver passes
paths via these env vars), argv paths as override, `/input` and `/output` as
fallback. Fully deterministic; no network, no randomness.

## Dev score

`grade-local --driver process`: **100 / 100** (13/13 tests passed).

| case | score | case | score |
| ---- | ----- | ---- | ----- |
| ex1  | 1.000 | p07  | 0.851 |
| p01  | 1.000 | p08  | 0.936 |
| p02  | 1.000 | p09  | 1.000 |
| p03  | 0.765 | p10  | 1.000 |
| p04  | 0.869 | p11  | 1.000 |
| p05  | 0.832 | p12  | 1.000 |
| p06  | 0.811 |      |       |

All 12 practice cases clear the 0.4 bar; ex1 scores 1.0. Runtime: all 13 dev
cases in ~0.8 s total (limit is 2 s per case). Three consecutive runs produce
byte-identical outputs.
