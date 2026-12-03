# Nonogram Solver

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/chnasa/nonogram-solver-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/chnasa/nonogram-solver-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A deterministic nonogram (picture logic puzzle) solver written in plain
TypeScript (Node 22 erasable syntax, no dependencies, no install).

Built for the make.fun bounty **"Build the best nonogram solver"**
($150, 10 puzzles per set, sizes 15–70, 60 s limit).

## How it works

1. **Exact line solver** — forward/backward dynamic programming per row and
   column, iterated to a fixed point with dirty-line tracking. Forced cells
   are fixed; a line with no consistent placement is a contradiction.
2. **Loopy belief propagation** — forward/backward message passing with
   damped updates and cavity marginals estimates, for every unknown cell,
   the probability it is filled.
3. **Stable decimation** — a cell is fixed only when its belief is extreme
   (≥ 0.999) in two consecutive rounds in the same direction, then the
   line solver propagates the consequences. Batches grow as rounds pass.
   A jittered single guess (seeded RNG) is used when no cell is stable.
4. **Conflict-directed repair** — when a fix contradicts, the most recent
   decision in the contradicting line is flipped (at most once per cell)
   and the grid is re-derived from the remaining decisions.
5. **Seeded restarts** — up to 4 attempts per large puzzle with different
   damping / batch caps / seeds, under a shared work budget (BP sweeps,
   never wall time). The budget reserves a first attempt for every later
   puzzle so no instance is starved.

Everything is deterministic: seeded RNG only, no wall clock, no network,
no environment reads. Two runs on the same input produce byte-identical
outputs.

## Usage

```sh
node main.ts
```

Reads puzzles from `$MAKEFUN_INPUT_DIR` (default `/input`), one folder per
puzzle id containing `puzzle.txt`. Writes `$MAKEFUN_OUTPUT_DIR/<id>/solution.txt`
for every id, always — a partial grid is written as `.` for unknown cells.

`puzzle.txt` format:

```
<width> <height>
<row 1 clues, space-separated, or 0>
...
<row H clues>
<col 1 clues>
...
<col W clues>
```

`solution.txt` format: one line per row, exactly `width` characters of
`#` (filled) or `.` (empty), newline after every row.

## Measured results (2 Dec 2026)

| Set | Score | Solved |
| --- | --- | --- |
| Practice (kit) | 900,000 | 9/10 |
| Fresh set A (2×10) | 900,000 / 800,000 | 17/20 |
| Fresh set B (2×10) | 800,000 / 1,000,000 | 18/20 |

Small (≤30) and medium (≤50) puzzles: 30/30 solved. Large (60–70):
14/20 — the remaining failures are instances where decimation paints
itself into a corner and no single-decision repair rescues the run.

Practice run: 14.9 s wall for 10 puzzles (limit 60 s).

## License

MIT — see `LICENSE`.
