# task-behavior

Behavioral analysis of the cbm-odor and cbm-vision search task: do mice use the cue to find the target, and what search strategy do they use instead?

## The task

Each trial hides one target cell in a 3 x 9 grid on the arena floor. The mouse finds it by putting its nose in the cell, then drinks at a port in the middle row, waits out the ITI, and the next trial starts.

| `flip_state` | Target | Cue |
|---|---|---|
| 0 | one of the 12 cells at the low-y end | at the low-y end |
| 1 | one of the 12 cells at the high-y end | at the high-y end |
| 2 | any of the 27 cells | none |

The cue is an odor (1% pinene) in cbm-odor and a stimulus on a monitor in cbm-vision. The odor goes off when the target is found; the visual stimulus stays on until the next trial starts.

The arena is divided along its long axis into three zones: `low` (y < 890 px), `high` (y >= 1068 px) and `mid`, the row between them that holds the ports.

## Data

| Experiment | Sessions analysed | Mice | Location |
|---|---|---|---|
| cbm-odor | each mouse's first ten `x` sessions from `x1` | 9 | `E:/cbm-odor/events` |
| cbm-vision | each mouse's first ten `v` sessions | 9 (the same mice) | `E:/cbm-vision/events`, falling back to `events_temp` |

- The input is each session's `events.csv` (one row per video frame). The Bonsai columns are used throughout: trial number, timestamp, nose position, target cell and flip state. The trajectory notebook also uses the SLEAP body centroid.
- The odor `o` and `t` sessions were shaping sessions and are not analysed. They are still reduced to trial and visit tables but dropped on load (`SESSION_TYPES` in `src/config.py`).
- Every mouse ran its vision sessions after its odor sessions.
- **Ten sessions per mouse per experiment.** For most mice that is x1-x10 and v0-v9. `x0` is left out because only three mice ran it. The exceptions:
  - 9007 has no `x7`, so its odor sessions are x1-x6 and x8-x11.
  - 9007 ran vision sessions 0 and 2 twice (`v0b`, `v2b`); the repeats count as sessions, so its ten run to v7.
  - 9009 has no `v6`, so its vision sessions run to v10.
  - 9000 ran only six vision sessions (v0-v5).
- In the loaded tables `session_num` is the session's position in the mouse's own sequence (1-10); `session` keeps the original name. The selection is set by `FIRST_SESSION` and `SESSIONS_PER_MOUSE` in `src/config.py`.

## Notebooks

Notebooks are numbered in reading order (renamed Dec 12, 2026; they had no numbers before). A `b` notebook is the
slide version of the notebook with its number, which stays the reference. Each analysis notebook ends with a summary of
its findings and caveats. Notebooks 1-12 run in any Python 3 kernel with the packages below; notebooks 13-15 need the
sldata kernel (cbmcore).

### 1. `1_odor_search_strategy.ipynb`

Do mice use the odor? Two behaviors are tested separately:

- **Direction**: from the middle row, which end does the mouse enter first?
- **Persistence and search cost**: odor trials against no-odor trials with the same target cell and start zone.

Result: the odor has no influence on which end mice go to. Odor trials are slightly cheaper than matched no-odor trials (path about 8% shorter; mice leave the correct end 3.4 percentage points less often).

`1b_odor_search_strategy_slides.ipynb`: its figures for slides, saved to `output/slides_odor_search/`.

### 2. `2_vision_search_strategy.ipynb`

The same analysis on cbm-vision.

Result: the visual stimulus has no detectable effect on direction, persistence or search cost.

`2b_vision_search_strategy_slides.ipynb`: its figures for slides, saved to `output/slides_vision_search/`.

### 3. `3_odor_vs_vision_search_strategy.ipynb`

The two experiments side by side, and compared within mouse.

Result: neither cue steers direction. The odor's small effect on persistence is larger than the stimulus's in 8 of 9 mice. Mice search about 17% more efficiently in the vision sessions even without a cue, most simply from more practice, so each cue is only ever compared with the no-cue trials of its own sessions.

### 4. `4_marginal_value.ipynb`

Treats each end of the arena as a patch and asks when mice abandon one for the other, and whether that follows the marginal value theorem.

Result: there is a typical persistence period of about 4 s, which is one run to the far wall and back; after that, leaving is roughly memoryless. That is about when a fresh patch stops paying, but mice do not leave sooner when the patch is already depleted, and they do not avoid cells they have already checked.

### 5. `5_search_trajectories.ipynb`

Describes the shape of the search paths (pausing, speed, turning, straightness, wall-following, cells checked per distance) and asks how it changes with experience and what distinguishes a mouse's good sessions.

Result: with experience mice pause less, cover more ground and leave the walls; their paths get only slightly straighter, and only between the odor and vision experiments. A good session is one in which the mouse moves more vigorously (faster, straighter, fewer pauses), but a given distance does not check more cells. Searches get slower and more tortuous the longer they last, so measures are compared at the same point in a search.

### 6. `6_odor_search_strategy_30min.ipynb`

`1_odor_search_strategy.ipynb` repeated on the trials that began in the first 30 minutes of each session, when mice are most engaged, followed by a comparison of the first 30 minutes with the rest of the session.

Result: mice are clearly less engaged after 30 minutes (fewer trials per minute, longer searches), but the odor effect is not stronger in the first 30 minutes. It is slightly weaker there than over the whole session, and nominally largest after 30 minutes, though that difference is not reliable.

### 7. `7_occupancy_centroid.ipynb`

Heat maps of where each mouse's body is in each behavioral epoch (search, retrieval, consumption), and for the search epoch: every session of every mouse, each mouse against the average mouse, the last three sessions minus the first three, and the best sessions minus the worst.

Result: each mouse has its own map and keeps it from the odor sessions to the vision sessions. Occupancy shifts from the walls to the interior over the whole history (wall lane 51% of search time to 42%) and in a mouse's best sessions compared with its worst, but changes little within either experiment.

### 8. `8_occupancy_nose.ipynb`

`7_occupancy_centroid.ipynb` with the SLEAP nose in place of the body centroid: where the mouse is checking, not where its body is.

Result: the same story as the body maps. The nose is outside the target grid, where no target can be, for 42% of search time in odor and 36% in vision; that share falls over the whole history (46% to 35%) and is lower in a mouse's best sessions than in its worst.

`8b_occupancy_nose_slides.ipynb`: its figures for slides (smoothed maps, mice named Mouse 1-9), saved to `output/slides/`.

### 9. `9_occupancy_uniformity.ipynb`

Reduces each session's nose map to one number, how evenly search time is spread over the target grid (normalized
entropy), and asks whether sessions with more trials are searched more evenly.

Result: within a mouse, yes in odor (r = 0.55, 9/9 mice), more weakly in vision (r = 0.29, 7/9), and not just through
experience. The index barely moves (0.92-0.99).

### 10. `10_distance_vs_trials.ipynb`

The same question for distance travelled and the path-shape measures of `5_search_trajectories.ipynb`.

Result: session distance tracks trials, but mostly by construction (every trial adds a walk to the port). Distance while
searching barely changes; what rises with trials is search speed (9/9 mice in both experiments).

### 11. `11_occupancy_flip.ipynb`

The nose maps of `8b_occupancy_nose_slides.ipynb` drawn separately for each flip state, matched by the target's end.

Result: the visual cue does not change the map. The odor does, but not by drawing the nose to its end: with the odor on,
mice spend more time beyond the far end row (15.3% of search time against 9.3%, 9/9 mice).

### 12. `12_flip_state_grids.ipynb`

The target grid of each flip state as transparent PNGs for overlaying on video, saved to `output/slides_flip/`.

### 13. `13_run_trajectories.ipynb`

What cbm-direction's and cbm-sr's +y and −y runs are, frame by frame and on average within and across mice, and how
much of the behavior they leave out. Runs follow the two projects' definitions exactly (`src/runs.py`, checked frame by
frame against their code).

Result (at 2 cm/s, the speed threshold since Dec 14, 2026): much of the search epoch is in no run (cbm-direction's runs
hold 58-62%, cbm-sr's 38-42%; 47-52% and 32-36% at the old 3 cm/s), mostly because the mouse is moving slower than
2 cm/s. A run is a fragment of movement (median 0.3-0.5 s, under a third of a cell to under one cell along y), not a
trip along the arena. +y and −y runs come from different places: run time piles up in the half a run is heading into,
and most mice keep the two directions in different lanes. cbm-direction's label covers 180° of heading, and 29-31% of
its run time is mostly sideways movement.

### 14. `14_rate_map_checks.ipynb`

Are cbm-direction's and cbm-sr's +y and −y rate maps right, and could their "separate maps" come from the two
directions sampling the arena differently (notebook 13)? Every high-SSI ob and hc unit of every session with ephys, both
run definitions at 2 cm/s (`src/ratemaps.py`): the maps against cbmcore's `PlaceMaps.rate_map`, a constant-rate cell,
position-only twins of each unit (its own pooled map, the real path, its own run-to-run variability; also with its speed
tuning, or placed by the body), split halves, occupancy thresholds, maps built at points from ahead of the nose to behind
the body, a spike-time shift sweep, and the projects' saved tables.

Result: the maps are normalized correctly (identical to cbmcore's; spikes per direction identical to cbm-sr's table),
and sampling alone leaves a cell's two maps nearly identical (twins' noise-free r 0.99-1.00). 69-79% of ob units (73-77%
of hc) have +y and −y maps more different than 95% of their twins', and split halves, well-sampled bins, speed tuning,
the reference point and spike timing do not remove it. hc and video clocks agree within a few frames. Not tested:
sniffing and nearing the water ports, which differ by direction at one place (notebook 15 measures the behavior).

### 15. `15_port_approach.ipynb`

Does the mouse run or sniff differently nearing a water port than leaving it, at the same distance? cbm-direction's RnP GLM
with the ports has a term for exactly that difference in a unit's rate, with speed and sniff rate in the model only as fixed
gains. On that model's definitions (`src/port_approach.py`: the port at the middle row's end bin, distance from the nose,
toward or away by the body's velocity on frames moving ≥ 2 cm/s, the port bins and pokes left out), search epoch, every
session for speed and the sessions with cbm-sniff's output for sniff rate: speed and sniff rate by distance, nearing against
leaving, for each port and mouse; from the low and from the high end; around port visits (pokes during the search and
reward visits); and the retrieval epoch for contrast.

Result: in both tasks and every mouse, the mouse moves faster nearing a port than leaving it within 5 cm (by 2-3 cm/s) and
slower from 10 cm out (by about 2 cm/s), and sniffs more slowly nearing a port than leaving it at nearly every distance (by
0.6-0.8 sniffs/sec over the GLM's range, more far from the port), the same from either end. The differences are within one
of the GLM's speed or sniff-rate bins (ratios 0.90-0.93).

## Code

The notebooks are the only code in the base directory. Everything they share is in the `src/` package, and the tables they load are in `output/`.

| File | What it does |
|---|---|
| `src/config.py` | Data paths, arena and grid geometry, zone boundaries, which sessions to analyse, thresholds. |
| `src/trials.py` | Reduces each session to one row per trial: search time, path length, zones entered, whether the mouse left the correct end. |
| `src/visits.py` | Breaks each search into visits to the two ends: residence time, outcome (switch or find), and when each target cell was first entered. |
| `src/trajectories.py` | Describes each search path on the SLEAP body centroid, by how long the search has been going, and totals the ground covered in each session. |
| `src/epochs.py` | Labels every frame as search (searching, including the ITI), retrieval (target found, heading to the port) or consumption (at the port), as in cbmcore.epochs. |
| `src/occupancy.py` | Builds occupancy maps per session (time per bin) for the body centroid and for the nose, one per epoch. |
| `src/occupancy_flip.py` | Nose occupancy maps split by flip state and the target's end, for notebook 11. |
| `src/runs.py` | Labels every search frame +y, −y or neither under cbm-direction's and cbm-sr's definitions, with the reason a frame is left out; writes the run tables, time budgets, occupancy and heading per direction to `E:/<experiment>/output/task_behavior_runs/`. Needs cbmcore. |
| `src/ratemaps.py` | Checks on cbm-direction's and cbm-sr's +y and −y rate maps, for notebook 14: maps against cbmcore's `PlaceMaps.rate_map`, position-only twins of every high-SSI ob and hc unit (place, speed and body), split halves, occupancy thresholds, a spike-time shift sweep and the center shift B; writes `E:/<experiment>/output/task_behavior_ratemaps/`. Needs cbmcore. |
| `src/port_approach.py` | Speed and sniff rate nearing a water port against leaving it, for notebook 15, on cbm-direction's port-GLM definitions (cbmcore's `arena.port_centers` and `port_approach`, `motion` and `sniff`, which cbm-direction uses too): profiles by distance, port, half, motion (toward, away, still) and epoch, and time courses around port visits; writes `E:/<experiment>/output/task_behavior_ports/`. Needs cbmcore. |
| `src/style.py` | Colors (mice take cbm-qc's palette), rcParams for notebooks and slides. |
| `src/stats.py` | Stratified two-group comparisons with permutation tests, per-mouse summaries, hazard and Kaplan-Meier estimates. |
| `output/` | The tables the notebooks load: `trials`, `visits`, `trajectories` and `sessions`, each as `<name>.csv` for odor and `<name>_vision.csv` for vision, plus the occupancy maps as `occupancy*.npz` (body centroid), `occupancy_nose*.npz` (nose) and `occupancy_flip_nose*.npz`, and the slide figures. Notebooks 13-15's tables are on E: instead (`src/runs.py`, `src/ratemaps.py`, `src/port_approach.py`), as the Dec 2, 2026 rule asks of new data. |

## Rebuilding

The notebooks read the tables in `output/`, so they run without the raw data. To rebuild the tables from `events.csv` (a few minutes each), from the base directory:

```
python -m src.trials          # both experiments; add `vision` or `odor` for one
python -m src.visits
python -m src.trajectories
python -m src.occupancy
python -m src.occupancy_flip
python -m src.runs            # sldata environment (needs cbmcore); writes to E:/<experiment>/output/task_behavior_runs/
python -m src.ratemaps        # sldata; ~20 min with 8 processes; writes to E:/<experiment>/output/task_behavior_ratemaps/
python -m src.port_approach   # sldata; ~2 min with 6 processes; writes to E:/<experiment>/output/task_behavior_ports/
```

Then re-run the notebooks. The matched comparisons use 5,000-shuffle permutation tests and take a minute or two per notebook.

Requires numpy, pandas, scipy and matplotlib; `src/runs.py`, `src/ratemaps.py`, `src/port_approach.py` and notebooks 13-15 also need cbmcore (the sldata
environment).

## Conventions used throughout

- **A search** runs from the first frame of a trial to the frame the target is found. Walking to the port, drinking and the ITI are not part of it. The occupancy notebooks instead use the lab's *search epoch* (`src/epochs.py`, as in cbmcore; notebook 13 takes it from cbmcore itself), which starts when the mouse leaves the port and so includes the ITI.
- **Position** is the nose point the task tracked online (`bonsai_centroid`). It sticks and jumps, so path shape in notebook 5 is measured on the SLEAP body centroid instead, and distances there are about 60% of the nose-path distances in notebooks 1-4.
- **Moving** (notebooks 13-14) means a body-centroid speed of at least 2 cm/s, the threshold every cbm project uses since Dec 14, 2026 (3 cm/s before).
- **Dropped everywhere**: trial 0 of each session (free reward) and trials where the target was never found.
- **Dropped from cost and patch analyses**: searches longer than 120 s (`MAX_SEARCH_S`), and trials with the target in the middle row.
- **Comparisons are stratified**: effects are computed within mouse and within the nuisance variables that matter (target cell, start zone, previous target's end), then summarised across mice. Position-based measures such as occupancy are avoided because a search ends at the target, which biases them toward the target's end.
- **A visit** to an end counts only if the nose gets at least one cell deep (`MIN_VISIT_DEPTH`); shallower entries are treated as hovering at the middle row.
# cbm-task-behavior
