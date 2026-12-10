# shoplearn: a Q-learner for the Lab 07 shop that remembers

![tests](https://github.com/meiirzhansatybaldiyev-hash/lab08-shoplearn/actions/workflows/tests.yml/badge.svg)

`shoplearn` trains tabular Q-learning on the one-product shop of Lab 07 (`lab08_core.py`), saves
what it learned to a checkpoint, and continues from that checkpoint in a later session **without
replaying the earlier days**. Training A days and then B more days gives the same Q table, bit
for bit, as training A + B days at once. The discount factor is γ = 0.95.

## Install (Python 3.12)

```bash
git clone https://github.com/meiirzhansatybaldiyev-hash/lab08-shoplearn.git
cd lab08-shoplearn
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # exact versions, see requirements.txt
```

All commands below are run from the repository root.

## Train, resume, evaluate

```bash
# 2000 days from scratch
python -m shoplearn train --fee 200 --days 2000 --seed 0 --out ck.json
# a later session: 1000 more days, continuing from the file
python -m shoplearn train --fee 200 --days 1000 --seed 0 --resume ck.json --out ck.json
# how good is the greedy policy of the saved table?
python -m shoplearn evaluate ck.json
```

`evaluate` prints one JSON object. After the two commands above (3000 days in total) it prints

```json
{"days_trained": 3000, "fee": 200, "seed": 0, "alpha": 0.5, "half_life": 50.0, "epsilon": 0.2,
 "gamma": 0.95, "score": 5432.083278649932, "optimum": 6065.478214693592,
 "regret": 633.39493604366, "policy": [5, 6, 0, 0, 3, 0, 0, 0, 0, 0, 0],
 "q_sha256": "4f2ac755e264f344c307850fb76e1e3117f0dba68d107bd7dea6d772be812180"}
```

the same as `train --fee 200 --days 3000 --seed 0` in one go. `policy[s]` is the order at stock
`s`; `optimum` is the score of value iteration; `regret = optimum - score`.

Optional training settings: `--alpha` (first step size, default 0.5, in (0, 1]), `--half-life`
(visits after which the step size halves, default 50, `inf` for a constant step) and `--epsilon`
(exploration, default 0.2, in [0, 1]). When resuming, `--fee` and `--seed` are still required and
must match the file; the other three are taken from the file and, if given, must match too.

## Compare the three routes of Lab 07

```bash
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

prints one JSON object with the optimum and one entry per route (`order-up-to sweep`,
`value iteration`, `Q-learning`) with the fields of `Comparison.rows()`. On this machine:

| route | runs | regret mean (tenge) | score sd |
|---|---|---|---|
| order-up-to sweep | 3 | 983.3 | 0.0 |
| value iteration | 1 | 0.0 | 0.0 |
| Q-learning, 3000 days | 3 | 566.2 | 222.8 |

## Errors

Every failure exits non-zero with one line on standard error, no traceback, and `--out` is not
written:

| exit code | when |
|---|---|
| 1 | checkpoint missing, unreadable, damaged (truncated, edited) or of an unknown format version; `--out` cannot be written |
| 2 | missing or out-of-range argument; `--resume` settings that do not match the checkpoint |

```
$ python -m shoplearn train --fee 100 --seed 0 --days 5 --resume ck.json --out x.json
shoplearn: error: resume settings do not match the checkpoint: --fee 100 (checkpoint has 200)
```

## Tests

```bash
pytest          # 60 tests, about a minute
ruff check .    # lint
```

The tests check, above all, the part that remembers: one session equals `run_q_learning`;
two or more sessions through files equal one (splits at episode boundaries included); resuming
steps the shop only for the new days; every damaged-file and bad-argument case fails cleanly.
GitHub Actions runs lint, the Lab 07 self-checks, the tests and the commands above on every push
(Ubuntu and Windows, Python 3.12): `.github/workflows/tests.yml`.

## Layout

```
lab08_core.py           supplied shop and harness (unchanged)
shoplearn/learners.py   bellman_backup, epsilon_greedy, q_update (Lab 07)
shoplearn/training.py   Settings, TrainingState, new_state, train (the resumable loop)
shoplearn/checkpoint.py JSON checkpoint: save (atomic), load (validated)
shoplearn/cli.py        argparse command line
tests/                  pytest suite
DESIGN.md               design notes
```
