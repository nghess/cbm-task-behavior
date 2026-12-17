# cbm-task-behavior

@README.md

## Working here

- Behavior only: this project covers every epoch on purpose (searches, occupancy by epoch), so the search-epoch-only
  rule (d:/code/CLAUDE.md) applies only where a notebook says it maps the search. It keeps the bad sessions, whose
  behavior is fine.
- Notebooks at the top level, numbered in reading order (a `b` notebook is the slide version of its number); everything
  they share is in `src/`, and the tables they load are in `output/` (rebuilt with `python -m src.<module>`, README
  "Rebuilding"). Keep README.md's notebook list and code table current.
- Notebooks 1-12 run in any Python 3 kernel and keep their own definitions (`src/config.py`, `src/epochs.py`, a copy of
  cbmcore's epochs). Notebooks 13-15 and `src/runs.py`, `src/ratemaps.py`, `src/port_approach.py` use the `sldata` kernel
  and cbmcore; new code should take sessions, epochs, units and per-unit tables (`cbmcore.stats`) from cbmcore.
- Moving means a centroid speed of at least 2 cm/s (decided Dec 14, 2026) wherever frames are filtered by speed.
- Outputs written under the data folder go to `E:/<experiment>/output/task_behavior_<name>/` with an `_about.txt`
  (`cbmcore.outputs.output_dir`).
- Figures follow cbm-qc's style (`src/style.py`; mice in cbm-qc's colors). Each analysis notebook ends with a summary of
  its findings and caveats.
