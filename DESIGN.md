# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Q table (11 × 11) | Saved (`null` where the order does not fit) | It is what was learned; it cannot be recomputed without replaying every day. |
| Visit counts per (stock, order) | Saved | The step size of the next update is `alpha / (1 + visits / half_life)`; without them the resumed run would use the wrong step sizes and drift from the one-run table. |
| Shop state: stock, day of the 100-day episode, demand generator state | Saved (`InventoryEnv.get_state()`) | The next day's demand and the episode reset after day 100 depend on them. |
| Agent's exploration generator state | Saved (`bit_generator.state`) | The next epsilon-greedy draws must continue the same random stream. |
| fee, seed, alpha, half-life, epsilon, gamma | Saved | They define the run; a resume checks the given arguments against them. |
| Days trained | Saved | Reported by `evaluate`; also checked against the sum of the visit counts. |
| Format name, version, SHA-256 of the body | Saved | To refuse foreign, future-version or damaged files. |
| Legality mask, transition model P and R | Recomputed | Fixed functions of the fee; cheap to rebuild. |
| Greedy policy, score, optimum (value iteration), regret, `q_sha256` | Recomputed by `evaluate` | Pure functions of Q and the fee; storing them could only make them stale. |

**Why not save only fee, seed and days and replay?** The program is deterministic, so a replay
would give the same table, but: (1) the cost grows with the total history. Every resume would
redo all earlier days, so N sessions of D days cost O(N²·D) instead of O(N·D), and the
assignment requires that resuming does not replay. (2) Replay depends on everything staying
the same: numpy's random stream, `lab08_core.py` and the three learner functions. A bug fix in
`q_update` or a numpy upgrade that changed `Generator.integers` would silently turn the old
checkpoint into a different table. A saved table is a record of what was actually learned.
(3) Settings that change between sessions could not be represented at all.

## 2. Tools and storage

- **Checkpoint format: JSON** (standard library). The alternative was `numpy.savez` (`.npz`).
  JSON keeps the nested generator states (PCG64 holds 128-bit integers) natively. Python writes
  each float in its shortest round-trip form, so Q comes back bit for bit (tested). The file is
  readable with any editor, and loading it cannot execute code (unlike pickle, which `.npz`
  needs for object arrays such as a generator state). `-inf` is not strict JSON, so illegal
  orders are written as `null` and an infinite half-life as `"inf"`. A SHA-256 of the canonical
  body detects truncation and hand edits. The file is written to a temporary file and then
  `os.replace`d, so a crash never leaves a half-written checkpoint and `--out` may equal
  `--resume`.
- **Command line library: `argparse`** (standard library). The alternative was `click`/`typer`.
  argparse needs no dependency, its sub-commands map directly onto `train / evaluate / compare`,
  and a custom `type=` per option gives range checks with exact messages. I override
  `ArgumentParser.error` so a bad argument is one line on stderr with exit code 2.
- **Test tool: `pytest`**. The alternative was `unittest`. Parametrised tests let one test cover
  many resume splits and damaged-file kinds, and `tmp_path` and `monkeypatch` make file tests
  and the "does not replay" test (counting `InventoryEnv.step` calls) short. CLI tests run
  `python -m shoplearn` in a subprocess, exactly as a user or the grading script does.
- **Dependency pinning: `requirements.txt` with `==`**. The alternative was `uv` with `uv.lock`.
  pip and venv ship with Python 3.12, so a stranger needs nothing extra. The file pins the full
  set (numpy, pytest, ruff and pytest's own dependencies), so CI and a fresh clone get the same
  versions. `pyproject.toml` holds only tool configuration (pytest, ruff).
- **CI: GitHub Actions** (`.github/workflows/tests.yml`). The alternative was GitLab CI, which
  would mean mirroring the repository. Actions runs on every push and pull request with Python
  3.12 on Ubuntu and Windows. It installs from `requirements.txt` and runs `ruff`, the Lab 07
  self-checks, `pytest` and the README commands as a smoke test.

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| Checkpoint missing | `checkpoint not found: FILE`, exit 1 | `test_missing_checkpoint` |
| Truncated / empty / not JSON / binary file | `... is damaged (not valid JSON)` or `cannot read`, exit 1, `--out` not written | `test_damaged_checkpoint[truncated, empty, not json, binary]` |
| JSON that is not a checkpoint | `... is not a shoplearn checkpoint`, exit 1 | `test_damaged_checkpoint[a list]` |
| Unknown format version | `... has format version 99; this program reads version 1`, exit 1 | `test_damaged_checkpoint[future version]` |
| Value edited by hand | `... damaged (checksum does not match)`, exit 1 | `test_damaged_checkpoint[edited value]` |
| Edited and re-hashed, but inconsistent (visits ≠ days) | `... is damaged: visit counts do not match`, exit 1 | `test_damaged_checkpoint[inconsistent but rehashed]` |
| Missing argument / no command | argparse one-line message, exit 2 | `test_missing_argument`, `test_no_command` |
| Argument outside its range (incl. `nan`) | `argument --X: must be ...`, exit 2, `--out` not written | `test_out_of_range_arguments` |
| Resume with different fee/seed/alpha/half-life/epsilon | `resume settings do not match the checkpoint: --fee 100 (checkpoint has 200)`, exit 2, `--out` untouched | `test_resume_mismatch`, `test_failed_resume_leaves_existing_out_untouched` |
| `--out` in a folder that does not exist | `cannot write ...`, exit 1 | `test_unwritable_out` |
| `compare --n-seeds 1` | exit 2 | `test_compare_needs_two_seeds` |

**Not handled:** two processes training into the same `--out` at the same time. Each write is
atomic, so the file is never corrupt, but the last writer wins and the other session's days are
lost without a warning. Handling it would take a lock file next to the checkpoint (created
with `O_EXCL`, removed on exit) or a compare-and-swap: keep the hash of the checkpoint that was
read and refuse to replace a file whose hash has changed since.

## 4. AI-use declaration

- **Tool:** Claude Code (Anthropic, model Claude Opus 5.5), a coding agent, in the Claude
  desktop app.
- **For what:** creating the repository from the template in the browser; writing the package,
  the tests, the CI workflow, `requirements.txt`, `pyproject.toml`, `README.md` and this file;
  running the tests and the program to get the numbers quoted.
- **Which parts it produced:** all of `shoplearn/`, `tests/`, `.github/workflows/tests.yml`,
  `requirements.txt`, `pyproject.toml`, `README.md` and `DESIGN.md`, and the additions to
  `.gitignore`. `lab08_core.py` is the supplied file, unchanged. I reviewed every file and can
  explain each line. Every number quoted here and in the README was printed by this program.
