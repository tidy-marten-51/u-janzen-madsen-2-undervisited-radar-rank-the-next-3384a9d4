# Undervisited Radar

[![make.fun live](https://make.fun/badge/live/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun bounty](https://make.fun/badge/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun prize](https://make.fun/badge/prize/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A Python 3.13 stdlib-only forecaster that ranks the Roblox games under 25,000 visits most likely to pass 100,000 visits within 30 days.

It fits a robust log-linear trend to each game's 14 daily visit counts (one-day spikes are detected and dropped), then scores every eligible game with a small logistic model — established games on growth slope, projected 30-day visits versus the visits still needed, favorites share and session length; new launches on launch size, favorites and session length inside the proven launch band. A week-strength signal (platform drift plus the share of growing games) answers with an empty list on weeks where nothing credibly breaks out, and the pick count is chosen to maximise the expected checker score. Dev phase: 100/100 points on the 13 public examples (leave-one-case-out: 100/100).
