# Plan benchmark

`benchmarks/bench_plan.py` runs the size ladder and the three baselines on hash samples of bridges, for 10 years and 2 actions, and prints one block per sample and budget level. The numbers below cover the examples panel only. Everything is an expected value under the fitted model, so the shares compare methods inside the model and say nothing about real bridges. The disclaimer in the README applies.

## How to run

Quick form, the one CI runs (a 0.02 percent hash sample from `examples/`, a 3 second MILP limit, one level, then the owner case):

```
python benchmarks/bench_plan.py --quick
```

The record below (examples panel, 60 second MILP limit, median of 3 runs):

```
python benchmarks/bench_plan.py --samples 0.1 0.25 1 5 --time-limit 60
```

Full samples need the NBI zips (`bridgeplan fetch`, then `--raw data/raw`). The default samples are 0.1, 1 and 5 percent of bridges; `--ten-percent` adds the 10 percent sample, which is best effort. Without `--raw` the script uses `examples/`, a 0.25 percent hash sample, so only samples up to 0.25 percent run and larger ones print a skip line. A smaller hash sample is a subset of a larger one, so cutting the examples panel to 0.1 percent gives the same bridges as a 0.1 percent sample of the full file. The solver time limit is 300 seconds unless `--time-limit` says otherwise. Other options: `--levels`, `--repeats` (1 to 25, default 3, used below 5,000 bridges), `--no-owner`.

## What a block prints

- Options before pruning (bridges x 2 actions x 10 years) and after pruning, and the time to build them.
- The LP bound, F (bridges the LP leaves fractional) and the LP time.
- MILP status, time (includes the LP), gap, the ladder step that finished and the heuristic flag. The gap is against the dual bound, the smaller of the LP bound and the MILP bound. It prints `open` when no finite bound exists, which happens when the LP does not finish inside the time limit; no finite gap is claimed for such a run. In every run below the LP finished, so every gap is finite. The heuristic flag is set only when the gap is above 0.
- For worst-first (all options), worst-first-menu and greedy ratio: time, objective, the objective as a share of the MILP objective, and the expected poor deck area share in year 10. The line above them gives the year-10 share with no work.
- The owner case takes the 200 bridges of the largest sample that run with the smallest key hash, at budget level 0.5. The "largest option" figure next to the yearly budget shows how large one replacement is next to a year of money.

The share of the MILP is against the best plan found. On a run that stopped at the time limit that plan may be below the optimum, so the share can be higher than the share of the optimum; the gap bounds the difference.

## Checks

The script exits 1 when the dual bound is below any baseline objective, or when a run with status optimal is below a baseline by more than the gap. The quick form runs these checks in CI (`tests/test_bench_plan.py`). The test file also reads the record below and checks that each share equals its objective over the MILP objective, and that the figures quoted in this page match the record.

## Record

Measured on 2026-11-25 with the command above, on one machine. The record is a copy of the script output (the two HiGHS banner lines are removed) and nothing reruns it. The machine ran other jobs at the same time (load average 25 to 41 on 10 cores), so times are inflated and vary from run to run. Objectives of runs that stop at the time limit also depend on the machine.

```
machine: macOS-27.2.1-arm64-arm-64bit-Mach-O, arm64, 10 cores
python 3.13.13, numpy 2.5.5, highspy 1.16.0
settings: time limit 60 s, gap 0.0001, seed 1
0.1 percent: 929 bridges in the sample, 668 in the plan, fit 0.1 s
0.1 percent, level 0.5: 668 bridges, yearly budget 3.67851e+06, largest option 1.18142e+08 (32.12 of a year)
  options 13360 before pruning, 10912 after; build 0.070 s
  LP 0.072 s, bound 191856, fractional bridges F 7
  MILP status time_limit, 46.075 s (includes the LP), gap 0.001509, step fix_and_solve, heuristic yes
  poor deck area share in year 10 without work: 0.1589
  method            seconds    objective   share of MILP   poor share y10
  worst_first         0.002       132664         0.7380           0.1399
  worst_first_menu    0.003       164331         0.9142           0.1355
  greedy_ratio        0.003       177449         0.9872           0.1338
  milp               46.075       179754         1.0000           0.1333
0.1 percent, level 1: 668 bridges, yearly budget 7.35701e+06, largest option 1.18142e+08 (16.06 of a year)
  options 13360 before pruning, 10912 after; build 0.125 s
  LP 0.066 s, bound 301958, fractional bridges F 8
  MILP status time_limit, 58.216 s (includes the LP), gap 0.001934, step fix_and_solve, heuristic yes
  poor deck area share in year 10 without work: 0.1589
  method            seconds    objective   share of MILP   poor share y10
  worst_first         0.006       244041         0.8631           0.1243
  worst_first_menu    0.003       260956         0.9229           0.1223
  greedy_ratio        0.006       280904         0.9935           0.1196
  milp               58.216       282753         1.0000           0.1192
0.1 percent, level 2: 668 bridges, yearly budget 1.4714e+07, largest option 1.18142e+08 (8.029 of a year)
  options 13360 before pruning, 10912 after; build 0.094 s
  LP 0.077 s, bound 466311, fractional bridges F 7
  MILP status time_limit, 58.232 s (includes the LP), gap 0.0006465, step fix_and_solve, heuristic yes
  poor deck area share in year 10 without work: 0.1589
  method            seconds    objective   share of MILP   poor share y10
  worst_first         0.005       388156         0.8649           0.1038
  worst_first_menu    0.009       396165         0.8827           0.1034
  greedy_ratio        0.020       440898         0.9824           0.0962
  milp               58.232       448786         1.0000           0.0953
0.25 percent: 2272 bridges in the sample, 1618 in the plan, fit 0.2 s
0.25 percent, level 0.5: 1618 bridges, yearly budget 6.93912e+06, largest option 1.18142e+08 (17.03 of a year)
  options 32360 before pruning, 29139 after; build 0.135 s
  LP 0.259 s, bound 386932, fractional bridges F 9
  MILP status time_limit, 58.262 s (includes the LP), gap 0.001732, step fix_and_solve, heuristic yes
  poor deck area share in year 10 without work: 0.1370
  method            seconds    objective   share of MILP   poor share y10
  worst_first         0.006       272434         0.7109           0.1188
  worst_first_menu    0.012       351139         0.9163           0.1135
  greedy_ratio        0.021       380586         0.9931           0.1128
  milp               58.262       383225         1.0000           0.1127
0.25 percent, level 1: 1618 bridges, yearly budget 1.38782e+07, largest option 1.18142e+08 (8.513 of a year)
  options 32360 before pruning, 29139 after; build 0.194 s
  LP 0.897 s, bound 603248, fractional bridges F 10
  MILP status time_limit, 58.247 s (includes the LP), gap 0.001253, step fix_and_solve, heuristic yes
  poor deck area share in year 10 without work: 0.1370
  method            seconds    objective   share of MILP   poor share y10
  worst_first         0.012       464789         0.7715           0.1071
  worst_first_menu    0.017       542264         0.9001           0.1032
  greedy_ratio        0.136       592377         0.9833           0.1000
  milp               58.247       602451         1.0000           0.0995
0.25 percent, level 2: 1618 bridges, yearly budget 2.77565e+07, largest option 1.18142e+08 (4.256 of a year)
  options 32360 before pruning, 29139 after; build 0.267 s
  LP 1.091 s, bound 903783, fractional bridges F 10
  MILP status time_limit, 58.282 s (includes the LP), gap 0.00334, step fix_and_solve, heuristic yes
  poor deck area share in year 10 without work: 0.1370
  method            seconds    objective   share of MILP   poor share y10
  worst_first         0.008       717107         0.8028           0.0928
  worst_first_menu    0.016       761899         0.8530           0.0903
  greedy_ratio        0.017       882512         0.9880           0.0826
  milp               58.282       893204         1.0000           0.0816
1 percent: skipped, it needs --raw (examples hold 0.25 percent)
5 percent: skipped, it needs --raw (examples hold 0.25 percent)
owner case, level 0.5: 200 bridges, yearly budget 359575, largest option 1.18142e+08 (328.6 of a year)
  options 4000 before pruning, 3584 after; build 0.078 s
  LP 0.013 s, bound 24182.5, fractional bridges F 3
  MILP status optimal, 16.138 s (includes the LP), gap 8.624e-05, step milp_optimal, heuristic no
  poor deck area share in year 10 without work: 0.1423
  method            seconds    objective   share of MILP   poor share y10
  worst_first         0.001      13965.7         0.9153           0.1372
  worst_first_menu    0.001      14388.4         0.9430           0.1372
  greedy_ratio        0.001      14623.3         0.9583           0.1370
  milp               16.138      15258.9         1.0000           0.1368
```

## Reading the record

- Six of the seven runs stopped at the 60 second limit (status time_limit, step fix_and_solve) and are heuristic; their gaps are 0.0006465 to 0.00334. The owner case finished with status optimal, gap 8.624e-05, in 16.138 seconds.
- The greedy ratio plan reached 0.9583 to 0.9935 of the MILP objective, worst-first-menu 0.8530 to 0.9430 and worst-first 0.7109 to 0.9153.
- Pruning removed 9.95 to 18.32 percent of the options before the solve.

## Limits

- Not measured: the 1, 5 and 10 percent samples, the full NBI files, the default 300 second limit, and the full-run targets in the spec (disk, RAM, build and evaluate times).
- Runs below 5,000 bridges use the median of 3 for the times; objectives, bounds and counts come from the first run.
- One machine, one seed (1), one set of library versions. A different highspy version can change the status, objective and times of a run that hits the time limit.
