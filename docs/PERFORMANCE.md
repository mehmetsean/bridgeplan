# Performance notes

## The regression block on examples/

What was measured: `measured.ci_block(Path("examples"))`, the computation behind `python scripts/make_measured.py --check` and the forecast part of `bridgeplan reproduce --quick`. A profile shows that almost all of its time goes to the EM fit of the Markov chains (`em_run` in src/bridgeplan/markov.py), which runs about 1.7 million EM steps on this panel.

Change: in each EM step the matrix powers of the same transition matrix were built twice, once for the step and once for the objective, and the allowed cells mask was rebuilt with `np.indices` on every call. `em_run` now builds the powers once per matrix and passes them to `em_step` and `objective`, and the mask is built once as a read-only array. `allowed_cells()` still returns a fresh copy. The result is the same: the JSON of the block matched main byte for byte in all six runs.

Machine: a 4-core Intel Xeon 2.30GHz cloud VM, Linux, Python 3.13, numpy 2.5.3.

Command: `python script.py` in a new process per run, where the script times `measured.ci_block(Path("examples"))` with time.perf_counter. Three runs each, switching between main and this change, median.

| | run 1 | run 2 | run 3 | median |
|---|---|---|---|---|
| before (main) | 157.0 s | 158.6 s | 166.1 s | 158.6 s |
| after | 124.3 s | 129.6 s | 129.6 s | 129.6 s |

About 18 percent faster on this machine. The plan and benchmark commands were not timed, because they need highspy, which is not installed on this machine.
