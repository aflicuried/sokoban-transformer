# Local run chronology (UTC, 2026-12-27)

- 20:58:11 — request received. Timing starts here, including data setup.
- 20:58:19 — created an empty repository. Used only official level files
  for data. First inspected the format of two training files.
- 21:03:00 — committed the evaluation protocol, source revision, file IDs
  and 32,000,000-step decoder budget. No model weights were supplied.
- 21:05:00 — exported the first weights after 6 min 49 s. 38,651 scalars,
  1,341 nonzero. No further edits to these weights.
- 21:05:34 — first dense checks on seven handmade boards. Five solved
  within 800 steps, a blocked board returned FAIL, and a corridor hit
  that short diagnostic cutoff. With a longer trace the corridor solved
  at step 1,120. This first model was committed at 21:06:10.
- 21:07:24 — compiled the same matrices to indexed attention and checked
  the handmade cases. No logical transitions were added to the runner.
- 21:07:48 — first 12 levels in each development file all passed replay.
- 21:08:18 to 21:09:03 — full development runs. All 1,000 unfiltered/train
  and 1,000 medium/train levels in the first files solved. No restarts or
  model selection. The diagnostic reruns below do not alter any score.
- 21:08–21:10 — compared 17 literal dense traces (five prefixes) plus
  four complete medium traces to the indexed version, then spot-checked
  20 additional dense transitions using stored early and late histories
  up to step 537,842. All rows were exactly equal. Two different replay
  implementations agreed on all 2,000 development results.
