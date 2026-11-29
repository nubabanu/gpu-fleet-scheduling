# Working on this repository

How to set it up, run the checks and make a change. Why each tool and setting is
there: [DECISIONS.md](DECISIONS.md).

## Set up, test, lint

```bash
python -m venv .venv && . .venv/bin/activate         # Python 3.12
pip install -r requirements-dev.txt
pip install pre-commit==4.7.0 && pre-commit install  # hooks run before every commit
pytest -q                                            # unit and queueing-theory tests
coverage run -m pytest -q && coverage report         # with coverage, as in CI
python -m fleetsim.calibrate --sample                # the calibration on the committed sample of keys
python scripts/make_tables.py --check                # the README tables match results/
pre-commit run --all-files                           # every hook, as CI runs them
```

## Layout

- `fleetsim/`: the simulator: cluster, policies, simulation, queueing theory, speeds, trace, metrics, statistics, the experiments, the validation and the calibration against the trace.
- `data/`: `speeds/`, Gavel's measured throughputs, and `trace/`, the committed samples of the Alibaba trace: six hours of jobs, and 200 repeated keys for the calibration.
- `scripts/`: `download_trace.py`, `derive_speeds.py`, and `make_tables.py`, which writes the README tables from `results/`.
- `results/`: one file per experiment.
- `dashboard/index.html`: replays two days of seed 0 from `results/`.
- `tests/`: the tests.

## Rules for every change

- Every number in the README comes from a file in `results/`. `scripts/make_tables.py` writes the tables, and CI checks that they match; never type a number by hand.
- Result files are written by the code. Never edit one by hand; run the code again.
- No dead code: no unused functions, arguments, settings or commented-out code.
- Comments say why, not what: no section banners, no emoji, no docstrings that repeat the signature, no marketing words.
- A new dependency, tool, limit or threshold gets a short entry in DECISIONS.md: why, and which alternative was rejected.
- Commits are authored as `Zuhal Karadavut <94466074+zuhalsicim@users.noreply.github.com>`; a message says what changed and why, with no trailers.
