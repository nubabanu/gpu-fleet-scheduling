# Decisions

Each entry: what was chosen, why, and what was rejected.

## Simulator and Scheduling Policies

### Exact queueing validation before trace replay (`fleetsim/queueing.py`, `fleetsim/validate.py`)

Before trusting multi-type replay numbers, the discrete-event engine is tested against closed-form Erlang-C (`M/M/1`, `M/M/4`, `M/M/16`, fractional GPU sharing `4 x 50 % == M/M/8`), Pollaczek-Khinchine (`M/D/1`), Kiefer-Wolfowitz pathwise server-freeing times, and Little's law (`L = lambda * W` integrated over exact event intervals). Rejected: validating only by unit tests on toy three-job traces, where subtle tie-breaking or area-integration bugs hide.

### Bucketed best-fit fractional placement and release-counter memoisation (`fleetsim/cluster.py`)

Fractional GPU requests (`< 100 %`) use best-fit over 99 integer free-capacity buckets per GPU type so whole GPUs stay intact for multi-GPU jobs in `O(1)` time independent of cluster size. Each failed `try_start(job, t)` records `cluster.release_count[t]` on the job; until a job finishes or migrates off type `t`, subsequent queue scans skip type `t` in `O(1)`. Rejected: scanning every GPU on every arrival, which makes busy-fleet simulations quadratic.

### Shadow prices from a Gavel-style LP vs greedy and expected-finish waiting (`fleetsim/policies.py`)

`AwareLP` solves a HiGHS linear program maximising normalised fleet throughput subject to per-type capacity and per-profile demand, using the inequality dual marginals as GPU shadow prices (`net_value = norm_speed - price`) with a finite patience cap (`max_wait`). Comparing `aware-greedy`, `aware-wait`, and `aware-lp` isolates how much gain comes from per-job affinity alone versus holding fast GPUs back for high-gain workloads.

### Optional network stall, off by default (`fleetsim/simulator.py`)

A placement that uses two or more GPUs can wait `network_delay` seconds with those GPUs held and no progress, including again after a migration. The default is 0, which is the flat model the published results were run with, so `results/` was not regenerated and the trace was not refit. The number is chosen by the caller. The Alibaba trace does not record a fabric delay, and this one does not pretend to: it is the same for every spanning placement, with no machine or switch map. A single GPU pays nothing, because the trace duration of a job already includes its own start-up, and multi-GPU stalls remain separate from same-GPU sharing contention (below). Rejected: a delay on every job; a per-machine topology, which needs a machine map the replay does not have; replaying the trace at a non-zero delay and replacing the published comparisons.

### Optional same-GPU sharing slowdown, off by default (`fleetsim/simulator.py`)

When fractional jobs share a physical GPU, `Simulator(..., sharing_slowdown=alpha)` scales each job's effective rate by `1 / (1 + alpha * (k - 1))` using the highest distinct co-tenant count `k` across its GPUs, checkpointing progress and rescheduling finish events for co-tenants whenever a job joins or leaves a shared GPU. The default is `0.0` so the published replays and `results/` stay identical and the Alibaba trace is not refit. Shared placements are counted in `Simulator.shared_gpu_placements`, and leaving `sharing_slowdown=0.0` logs a one-time warning on the first shared placement so the isolated-sharing assumption is explicit rather than silent. Rejected: hard-coding an uncalibrated slowdown into the default replay or replacing the published comparisons without trace-level interference measurements.

## Checks and CI

### pre-commit runs the checks

One file, `.pre-commit-config.yaml`, lists every check with a pinned version. The same hooks run locally before each commit and in CI on every push (job `pre-commit` in `.github/workflows/ci.yml`), so a check cannot pass in one place and fail in the other. Rejected: a Makefile or a script, which runs only when someone remembers it, and pre-commit.ci, which needs a GitHub App with write access to the repository.

### Basic file checks (pre-commit-hooks)

`check-yaml` and `check-toml` stop config files that would not parse, `check-merge-conflict` stops leftover conflict markers, `check-added-large-files` stops a file over 500 kB from being committed by accident, and two fixers remove trailing spaces and add the final newline, so diffs show only real changes. No hook touches `data/` and `results/`: those files are written by code and must stay byte for byte as it wrote them.

### ruff check and ruff format

One fast tool for lint, import order and formatting. It used to run as a step of the test job; now it runs once, in the pre-commit job, at the same version (0.17.6) as in `requirements-dev.txt`. Rejected: flake8, isort and black, three tools for what ruff does alone.

### mypy --strict, vulture and import-linter

`mypy --strict`, `vulture` and `import-linter` run in the `check` job of `.github/workflows/ci.yml` over `fleetsim/` and `tests/`. Two `import-linter` contracts enforce the six-layer package DAG and keep `fleetsim.cluster` and `fleetsim.simulator` decoupled from scheduling policies, trace I/O, and experiment runners.

### typos

Finds misspelled words in code, comments and the README. It knows a list of common misspellings and flags nothing else, so most names and units pass. It only reports: a German word or a name that looks like a misspelling would otherwise be "corrected" in place. Rejected: codespell, which does the same with a longer list of exceptions to keep.

### actionlint

Checks the workflow files before they are pushed: syntax, `${{ }}` expressions, the inputs of known actions, and every `run:` script through ShellCheck where ShellCheck is installed (as on GitHub's runners). Rejected: finding these errors only when a run fails.

### zizmor

Security checks for the workflows: actions not pinned to a commit, the checkout token left in the workspace, permissions wider than needed, values from outside pasted into shell commands. Rejected: reviewing workflows by eye only; zizmor knows the attacks that have hit real projects and runs on every change.

### gitleaks

Stops a commit that contains a key, a token or a password. Before a commit it reads what is staged; in CI, where nothing is staged, the step "No secret in any commit" reads the whole history (hence `fetch-depth: 0`). GitHub's secret scanning and push protection are on as well, but they act only when a commit reaches GitHub; gitleaks stops it before it leaves the machine. Rejected: the gitleaks GitHub Action, a second copy of the same tool with a version of its own to keep up to date.

### Coverage in the run summary

The tests run under coverage.py (`coverage run -m pytest`, with branch coverage), and `coverage report --format=markdown` writes the table into the run summary, so every run shows what the tests reach. Coverage counts the package `fleetsim/`; the scripts in `scripts/` and the command-line entry points run in the smoke step. The floor `fail_under = 80` in `pyproject.toml` fails the run when coverage drops: 81.3 % on 29 Nov 2026, rounded down to the multiple of 5 at least one point below, so that a small difference between Linux and Windows runs cannot fail it. Rejected: Codecov, a third-party app with a token; coverage comments on pull requests, which need a bot with write access; pytest-cov, a plugin for what one more command does.

### pip-audit

`.github/workflows/pip-audit.yml` installs the packages the way CI installs them for the tests and checks every installed package, the dependencies of the dependencies included, against the Python advisory database: on pull requests, on pushes to `main` and every Monday, because new advisories appear without any change here. Rejected: Dependabot alerts alone, which see only the packages named in the requirement files, and `pypa/gh-action-pip-audit`, a wrapper around the same tool whose last release is from August 2024.

### Actions pinned to commit SHAs

A tag such as `v7` can be moved to other code; a commit SHA cannot. The version stays as a comment, and Dependabot updates both. Every checkout sets `persist-credentials: false`, because no job pushes, and the token of every job may only read the repository (`contents: read`); only the CodeQL job may also write its findings (`security-events: write`). Rejected: tags, which trust the action's owner and everyone who can push to it.

### Dependabot

Once a week, one grouped pull request per ecosystem: GitHub Actions, the pre-commit hooks and pip (`requirements*.txt`). A release is proposed only when it is seven days old, so a broken or hijacked release is usually withdrawn before it gets here. `requirements.txt` holds the versions the results were computed with (numpy, pandas, scipy). Its pull requests are never merged automatically: a bump to one of these pins needs a new run of the experiments first, and is merged together with that run's results or closed. Rejected: Renovate, which needs an app, and updating by hand, which does not happen.

### CodeQL

GitHub's code scanning for the Python code: injection, path traversal, unsafe deserialisation, weak cryptography. It runs on pushes to `main` and on pull requests, and its findings appear under Security > Code scanning. Rejected: Bandit, which looks at one statement at a time, while CodeQL follows a value from where it enters to where it is used.

### CONTRIBUTING.md

The contributor guide (setup, checks, layout, rules for every change) is `CONTRIBUTING.md`, the file GitHub links when someone opens an issue or a pull request. Rejected: rules spread over the README, where nobody looks for them before a change.

## Calibration against the trace

### Repeated jobs as the measurement

The trace never runs one job on two GPU types on purpose, but PAI gives repeated instances one `group` tag (same entry script, command-line parameters, data sources and sinks), and many groups ran on several types. Their run times are the only measured evidence in the trace about speed per type, so `fleetsim/calibrate.py` tests the speed table against them. Rejected: taking the benchmark table on trust, when the README already calls it the whole game.

### A key is the group plus the exact GPU request

Two runs of one script that ask for different GPUs are different jobs: more workers or a larger share of a GPU change the run time. Rejected: the group alone, which mixes them. A check on 29 Nov 2026 with the CPU and memory request added to the key gave the same gamma to two decimals, so the key stays simple.

### Successful runs on one GPU type only

Only Terminated runs did all their work (the trace's own README: only Terminated tasks are successful); a failed run stops at some arbitrary point. A run whose GPU tasks used two types has no single type to credit. Rejected: keeping Failed runs as the replay does. There they count because they held GPUs; here only finished work says anything about speed.

### Median per key and type

The runs of one key vary: inputs change, hosts are busy. The median ignores the odd run that hung or stopped early. Rejected: the mean, which one hung run can double.

### Log ratios and one exponent

Speeds multiply, so ratios are compared on a log scale. There the sensitivity experiment's knob, every relative speed raised to the power gamma, becomes a line through the origin: measured = gamma x predicted. Least squares through the origin gives gamma in closed form, the sum of x times y over the sum of x squared. Rejected: an intercept, which would absorb a difference between types that does not depend on speed and has no counterpart in the simulator; a free speed per type, five numbers instead of one and no link back to the benchmark table.

### The prediction averages over the job types a run can get

The replay gives an untagged job one of the 26 job types at random and a tagged job one of its family's (`SpeedTable.profiles_for`, used by both). The calibration predicts each key's ratio as the mean log ratio over that same set, so it tests the table exactly as the replay uses it.

### Bootstrap over keys

A key that ran on three types gives three pairs that share its run times, so the pairs are not independent; resampling whole keys keeps that dependence in the interval. With thousands of keys, 2,000 draws fix the 2.5 and 97.5 percentiles. Rejected: the regression formula for the standard error, which assumes independent pairs.

### Four cuts

All runs; keys of one task and one instance whose runs take over 30 minutes, where start-up and waiting between tasks matter least; tagged runs, whose family and so whose prediction is specific; BERT, the largest tagged family. The 30 minutes were set before that cut was first run. Rejected: tuning the threshold to the result.

### Long keys chosen by the geometric mean over types

The long cut keeps whole keys, by the geometric mean over the key's GPU types of its median run time on each. With noise of the same size on every type, that level is uncorrelated with every difference between types, so the choice favours no type. Rejected: keeping each run over 30 minutes, which drops a fast type's runs first and pulls every ratio toward 1 (the first version did this; with the fix, gamma for the cut went from 0.00 to 0.05); keeping keys by their fastest or slowest type, which biases the ratio one way or the other.

### Host CPU cores in fleet.csv

The machines of each GPU type also differ in CPU cores per GPU: 12 for MISC, V100 and V100M32, 32 for P100, 48 for T4. A run held back by work on the CPU would follow the cores, not the GPU, so the README shows them next to the ratios. Only the T4 rows fit that reading, and a job gets the cores it asked for, not the host's, so the README calls it a lead. Rejected: leaving them out, which would hide a candidate reason a reader would ask about.

### Two more rows in the sensitivity table: gamma 0.1 and 0.2

The replay is not run at a fitted gamma directly: the fit depends on the cut, and over all keys it is negative, which would rank the oldest GPUs first. A GPU is not slower because it is newer, so a negative value points to the runs or the hosts, not to speed. Instead the sensitivity experiment gained two round values that bracket the positive fits: 0.1, about the upper end of the interval for long single runs, and 0.2, above BERT's fit. Every earlier row of that table came out the same when it was run again. Rejected: a replay at a negative gamma; a replay at each cut's exact value, which would tie the experiments to the calibration's output file.

### Pairs with fewer than 30 keys are left out of the README table

The median of a handful of keys moves a lot with one key more or less. The rows stay in `results/calibration.json`. Rejected: showing every pair, where a line resting on one key reads as strongly as one resting on thousands.

### A committed sample of 200 keys

CI does not download the 150 MB trace, so `python -m fleetsim.trace --sample` also writes every run of 200 keys drawn at random with seed 0 (89 kB), and CI runs the calibration on it. Rejected: testing only on synthetic runs, which would not catch a change in the processed format.

### Not yet: the sensor table

The trace's `pai_sensor_table` (388 MB compressed, as the trace's README lists it) holds each instance's average CPU and GPU use over its lifetime. It can test directly whether these runs were held back by the CPU. It is not part of the download yet; it is the next step.
