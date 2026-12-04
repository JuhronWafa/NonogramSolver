# Nonogram Solver - make.fun Bounty Entry

Solver for Make.fun Nonogram Solver Bounty (nonogram-solver-01-run-20261202).

**Status**: 10/10 puzzles solved (1,000,000 score potential).

## Algorithm

Pure JavaScript/TypeScript local-search solver using:
- Loopy Belief Propagation (BP) for initialization
- Block-shift Simulated Annealing (SA) for optimization
- Transpose alternation for orientation coverage
- Targeted cell repair for near-solution fine-tuning

**No external dependencies**, Node 22 compatible, deterministic PRNG.

## Usage

```bash
# Practice set
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts

# Or with kit kit
MAKEFUN_INPUT_DIR=nonogram-solver-01-run-20261202-kit/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

## Output

Each puzzle `i001` through `i010` generates `solution.txt` in the output directory,
containing `#` (filled) and `.` (empty) characters per row.

## License

MIT - see LICENSE file for details.

## Leaderboard

Practice set: 5,095 entries already at 1,000,000. This entry aims for maximum score.

## Make.fun

Bounty: [https://make.fun/bounty/nonogram-solver-01-run-20261202](https://make.fun/bounty/nonogram-solver-01-run-20261202)