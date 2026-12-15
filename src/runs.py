"""+y and -y runs exactly as cbm-direction and cbm-sr define them, and what each definition leaves out.

Both projects label a frame by which way the SLEAP body centroid is moving along the arena's long axis, and place it
by the SLEAP nose. What they share (cbm-direction src/cbmdir/data.py, cbm-sr src/cbmsr/data.py and direction.py):

  velocity   of the body centroid, in cm/s: Gaussian-smoothed over SMOOTH_FRAMES frames within stretches without a
             frame gap longer than MAX_GAP_MS, then np.gradient against time.
  frames     from trial 1 on, in cbmcore's search epoch (which includes the ITI), moving at >= MIN_SPEED (2 cm/s since
             Dec 14, 2026; 3 cm/s before), with the nose inside cbmcore's arena.PLACE_BOX.
  direction  +y (toward the high-y end) when the centroid's vy > 0.

Where they differ:

  direction  (cbm-direction's model frames and `segments`) Every such frame is +y or -y by the sign of vy alone, however
             sideways the movement. Frames with the nose in a water port's bin (129 px grid) or a port poked are left out
             (`drop_ports`). A segment is a stretch of consecutive frames of one sign, broken by a gap > MAX_GAP_MS or a
             frame left out. cbm-direction's model frames also need a sniff rate; that is not applied here.
  sr         (cbm-sr's `sector_of` and `direction.passes`, ob analyses on load_search) A moving frame is +y or -y only if
             it moves mostly along y (|vy| >= |vx|); +x and -x frames are left out. A pass is a stretch of at least
             MIN_PASS_FRAMES consecutive frames of one sector, broken by a gap > MAX_GAP_MS; shorter ones are left out.

Every search frame is either in a run (label +1 / -1) or left out for the first of REASONS it meets.

Clock: both projects use timestamp_ms (the ephys clock). Sessions not synced to ephys (cbm-vision's events_temp) use
bonsai_ts instead, as the `clock` column says.

Writes, per experiment, to E:/<experiment>/output/task_behavior_runs/:
  runs.csv.gz  one row per run (segment or pass) of either definition: direction, frames, duration, trial, flip state,
               active search, and where it starts and ends (body centroid and nose, px).
  budget.csv   per session and definition, seconds of search epoch in runs (+y, -y) and left out for each reason.
  maps.npz     per session (in budget.csv's session order): nose occupancy in s [session, definition, direction, y bin,
               x bin] (occupancy.py's bins) and of the whole search epoch [session, y bin, x bin]; time per heading of the
               body [session, definition, direction, HEADING_BINS] and of all moving search frames [session,
               HEADING_BINS]; and the mean path from a run's start, as sums over runs of the centroid's displacement
               [session, definition, direction, (n runs, dy, dx, |dx|), ALIGN_FRAMES + 1].

Run as a script from the directory above: `python -m src.runs` for every experiment, `python -m src.runs vision` for
one. Needs cbmcore (the sldata environment).
"""
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from cbmcore import arena, epochs, events, load_events, outputs
from cbmcore.place import PlaceMaps

from . import config as cfg
from .occupancy import X_EDGES, Y_EDGES
from .trials import analysed, discover_sessions

# shared by cbm-direction and cbm-sr
POINT, BODY = 'nose', 'centroid'      # where the mouse is; which way it is going
SMOOTH_FRAMES = 3                     # Gaussian sd (frames, ~0.1 s) on the centroid before its velocity
MAX_GAP_MS = 100.0                    # longer frame gaps break velocity stretches, segments and passes
MIN_SPEED = 2.0                       # cm/s (3 until Dec 14, 2026; the user's decision, for every cbm project)
# cbm-direction
DIRECTION_BIN_PX = arena.DEFAULT_BIN_PX       # 129 px: its place-map grid, on which the port bins are found
PORTS_PX = {'left': (24, 968), 'right': (852, 988)}
# cbm-sr
SR_BIN_PX = 43                        # its fine place-map grid (the in-box test is the same as on 129 px bins)
MIN_PASS_FRAMES = 5

DEFINITIONS = ('direction', 'sr')
DEF_LABEL = {'direction': 'cbm-direction', 'sr': 'cbm-sr'}
DIRECTIONS = (1, -1)                  # +y, -y; index 0 and 1 in the arrays of maps.npz
REASONS = ('trial 0', 'outside box', 'still', 'ports', 'sideways', 'short pass')   # 'ports' only cbm-direction;
                                                                                   # 'sideways', 'short pass' only cbm-sr
HEADING_BINS = np.linspace(0, 360, 37)        # degrees, camera coordinates: 90 = +y, 270 = -y
ALIGN_FRAMES = 60                     # mean path from a run's start: up to 60 frames (~2 s)

OUT_NAME = 'task_behavior_runs'
EXPERIMENT_DIR = {'odor': 'cbm-odor', 'vision': 'cbm-vision'}
ABOUT = (f"cbm-task-behavior src/runs.py: +y and -y runs as cbm-direction and cbm-sr define them (search epoch, moving >= {MIN_SPEED:g} cm/s), what "
         "each leaves out, run tables, occupancy and heading per direction; read by 13_run_trajectories.ipynb")
KEYS = ['mouse', 'session', 'session_type', 'session_num']
COLUMNS = list(dict.fromkeys([*epochs.COLUMNS, 'trial_number', 'flip_state', 'timestamp_ms',
                              *events.xy(POINT), *events.xy(BODY)]))


def velocity(t_ms, bx, by, smooth_frames=SMOOTH_FRAMES, max_gap_ms=MAX_GAP_MS):
    """(vx, vy) in cm/s of the body, as cbm-direction's and cbm-sr's data.velocity."""
    t = np.asarray(t_ms, float) / 1000.0
    stretch = np.r_[0, np.cumsum(np.diff(t_ms) > max_gap_ms)]
    vx, vy = np.full(len(t), np.nan), np.full(len(t), np.nan)
    for r in np.unique(stretch):
        i = np.flatnonzero(stretch == r)
        if len(i) < 2:
            continue
        sx = gaussian_filter1d(np.asarray(bx, float)[i], smooth_frames)
        sy = gaussian_filter1d(np.asarray(by, float)[i], smooth_frames)
        vx[i], vy[i] = np.gradient(sx, t[i]), np.gradient(sy, t[i])
    return vx / arena.PX_PER_CM, vy / arena.PX_PER_CM


def in_box(x, y, bin_px):
    """Place-map bin of each nose position on a project's grid (-1 outside PLACE_BOX), as both projects' `build`."""
    pm = PlaceMaps([0, 1], [0, 1], [0, 1], bin_px=bin_px)
    return arena.bin_index(np.asarray(x, float), np.asarray(y, float), pm.x_edges, pm.y_edges), pm


def port_bins():
    """cbm-direction's port bins on its 129 px grid."""
    _, pm = in_box([0], [0], DIRECTION_BIN_PX)
    x, y = zip(*PORTS_PX.values())
    return np.unique(arena.bin_index(np.array(x, float), np.array(y, float), pm.x_edges, pm.y_edges))


def stretches(on, key, gap):
    """Id of each frame's stretch of consecutive `on` frames with the same `key`, broken where gap is True (-1 off)."""
    start = on & (gap | np.r_[True, ~on[:-1]] | np.r_[True, key[1:] != key[:-1]])
    return np.where(on, np.cumsum(start) - 1, -1)


def label_frames(ev, clock, min_speed=MIN_SPEED):
    """One row per frame of an events table (in clock order): positions, the body's velocity, and for each definition
    its label (`dir_<def>`: +1, -1, or 0 out of runs), run id (`run_<def>`, -1 out of runs) and why a search frame is
    out (`why_<def>`: index into REASONS, -1 in a run or outside the search epoch). min_speed in cm/s."""
    t_ms = ev['timestamp_ms' if clock == 'ephys' else 'bonsai_ts'].to_numpy(float)
    epoch = epochs.label_epochs(ev)
    x, y = (ev[c].to_numpy(float) for c in events.xy(POINT))
    bx, by = (ev[c].to_numpy(float) for c in events.xy(BODY))
    vx, vy = velocity(t_ms, bx, by)
    speed = np.hypot(vx, vy)
    trial = ev['trial_number'].to_numpy()
    search = epoch == epochs.SEARCH
    gap = np.r_[True, np.diff(t_ms) > MAX_GAP_MS]
    f = pd.DataFrame(dict(t_ms=t_ms, dt=events.frame_durations_s(t_ms), x=x, y=y, bx=bx, by=by, vx=vx, vy=vy,
                          speed=speed, trial=trial, flip=ev['flip_state'].fillna(-1).to_numpy(int), search=search,
                          active=search & ev['target_cell'].notna().to_numpy() & ~np.asarray(events.as_bool(ev['iti']), bool)))
    poke = np.asarray(events.as_bool(ev['poke_left']), bool) | np.asarray(events.as_bool(ev['poke_right']), bool)
    plus = vy > 0                                               # NaN vy is -y, as in cbm-direction (such frames are still)

    # cbm-direction: sign of vy on moving frames in the box, without the ports
    b, _ = in_box(x, y, DIRECTION_BIN_PX)
    base_reasons = [trial <= 0, b < 0, ~(np.nan_to_num(speed) >= min_speed)]
    ports = np.isin(b, port_bins()) | poke
    on = search & ~np.any(base_reasons, axis=0) & np.isfinite(np.arctan2(vy, vx)) & ~ports
    f['run_direction'] = stretches(on, plus, gap)
    f['dir_direction'] = np.where(on, np.where(plus, 1, -1), 0)
    f['why_direction'] = _why(search, on, base_reasons + [ports, np.zeros_like(on), np.zeros_like(on)])

    # cbm-sr: sectors of 90 degrees; +y and -y passes of at least MIN_PASS_FRAMES frames
    b, _ = in_box(x, y, SR_BIN_PX)
    base_reasons = [trial <= 0, b < 0, ~(np.hypot(np.nan_to_num(vx), np.nan_to_num(vy)) >= min_speed)]
    along_y = np.abs(np.nan_to_num(vy)) >= np.abs(np.nan_to_num(vx))
    use = search & ~np.any(base_reasons, axis=0)
    sector = np.where(use, np.where(along_y, np.where(np.nan_to_num(vy) > 0, 0, 1), np.where(np.nan_to_num(vx) > 0, 2, 3)), -9)
    candidate = use & along_y
    run = stretches(use, sector, np.r_[False, np.diff(t_ms) > MAX_GAP_MS])
    size = np.bincount(run[candidate], minlength=run.max() + 1 if candidate.any() else 0)
    long_enough = candidate & (size[np.clip(run, 0, None)] >= MIN_PASS_FRAMES)
    run_sr = np.full(len(f), -1)
    run_sr[long_enough] = np.searchsorted(np.unique(run[long_enough]), run[long_enough])   # passes numbered 0, 1, ...
    f['run_sr'] = run_sr
    f['dir_sr'] = np.where(long_enough, np.where(sector == 0, 1, -1), 0)
    f['why_sr'] = _why(search, long_enough, base_reasons + [np.zeros_like(on), use & ~along_y, candidate & ~long_enough])
    return f


def _why(search, in_run, reasons):
    """Index of the first reason each search frame outside a run meets (-1 in a run or not search)."""
    why = np.full(len(search), -1, np.int8)
    left = search & ~in_run
    for k, r in enumerate(reasons):
        hit = left & r
        why[hit] = k
        left &= ~r
    if left.any():
        raise RuntimeError(f'{left.sum()} search frames are out of runs for no listed reason')
    return why


def run_table(f, d):
    """One row per run of definition d."""
    run = f[f'run_{d}'].to_numpy()
    g = f[run >= 0].assign(run=run[run >= 0]).groupby('run')
    first, last = g.head(1).set_index('run'), g.tail(1).set_index('run')
    step = np.r_[0, np.hypot(np.diff(f['bx'].to_numpy()), np.diff(f['by'].to_numpy()))]
    t = pd.DataFrame(dict(definition=d, direction=first[f'dir_{d}'], frames=g.size(), duration_s=g['dt'].sum(),
                          t_start_s=(first['t_ms'] - f['t_ms'].iloc[0]) / 1000, trial=first['trial'],
                          flip=first['flip'], active=g['active'].all(),
                          by0=first['by'], by1=last['by'], bx0=first['bx'], bx1=last['bx'],
                          y0=first['y'], y1=last['y'], x0=first['x'], x1=last['x'], path_px=_path(step, run, len(first))))
    return t.reset_index(drop=True)


def _path(step, run, n_runs):
    """Body path length (px) within each run (ids 0 .. n_runs - 1): the steps between its frames."""
    inside = np.r_[False, (run[1:] == run[:-1]) & (run[1:] >= 0)]
    return np.bincount(run[inside], weights=step[inside], minlength=n_runs)[:n_runs]


def aligned(f, d):
    """[direction, (n, dy, dx, |dx|), ALIGN_FRAMES + 1]: sums over runs of the body's displacement k frames after the
    run's first frame, for runs still going at k."""
    out = np.zeros((2, 4, ALIGN_FRAMES + 1))
    run = f[f'run_{d}'].to_numpy()
    bx, by, lab = f['bx'].to_numpy(), f['by'].to_numpy(), f[f'dir_{d}'].to_numpy()
    starts = np.flatnonzero((run >= 0) & np.r_[True, run[1:] != run[:-1]])
    for s in starts:
        n = np.flatnonzero(run[s:min(s + ALIGN_FRAMES + 1, len(run))] == run[s])
        n = n[n == np.arange(len(n))]                         # consecutive frames of the run only
        k = DIRECTIONS.index(lab[s])
        dy, dx = by[s + n] - by[s], bx[s + n] - bx[s]
        out[k, 0, n] += 1
        out[k, 1, n] += dy
        out[k, 2, n] += dx
        out[k, 3, n] += np.abs(dx)
    return out


def load_session_events(path):
    """(events, clock) of one session's events.csv: the ephys clock, or bonsai_ts where the session is not synced."""
    try:
        return load_events(path, columns=COLUMNS, clock='ephys'), 'ephys'
    except ValueError:
        return load_events(path, columns=[c for c in COLUMNS if c != 'timestamp_ms'], clock='bonsai'), 'bonsai'


def session_runs(path):
    """(runs, budget rows, arrays) for one session's events.csv."""
    ev, clock = load_session_events(path)
    f = label_frames(ev, clock)
    dt = f['dt'].to_numpy()
    occ = lambda m: np.histogram2d(f['y'][m], f['x'][m], bins=[Y_EDGES, X_EDGES], weights=dt[m])[0]
    heading = np.mod(np.degrees(np.arctan2(f['vy'], f['vx'])), 360).to_numpy()
    head = lambda m: np.histogram(heading[m], bins=HEADING_BINS, weights=dt[m])[0]
    search = f['search'].to_numpy()
    moving = search & (np.nan_to_num(f['speed'].to_numpy()) >= MIN_SPEED)

    runs, budget = [], []
    maps = np.zeros((len(DEFINITIONS), 2, len(Y_EDGES) - 1, len(X_EDGES) - 1))
    heads = np.zeros((len(DEFINITIONS), 2, len(HEADING_BINS) - 1))
    align = np.zeros((len(DEFINITIONS), 2, 4, ALIGN_FRAMES + 1))
    for i, d in enumerate(DEFINITIONS):
        lab, why = f[f'dir_{d}'].to_numpy(), f[f'why_{d}'].to_numpy()
        runs.append(run_table(f, d))
        row = dict(definition=d, clock=clock, search_s=dt[search].sum())
        row.update({'+y': dt[lab == 1].sum(), '-y': dt[lab == -1].sum()})
        row.update({r: dt[why == k].sum() for k, r in enumerate(REASONS)})
        budget.append(row)
        for k, sign in enumerate(DIRECTIONS):
            maps[i, k] = occ(lab == sign)
            heads[i, k] = head(lab == sign)
        align[i] = aligned(f, d)
    arrays = dict(maps=maps, search_map=occ(search), heading=heads, moving_heading=head(moving), align=align)
    return pd.concat(runs, ignore_index=True), budget, arrays


def build_runs(experiment='odor', verbose=True):
    sessions = pd.DataFrame(discover_sessions(experiment))
    used = analysed(sessions, experiment)[['mouse', 'session']]
    sessions = sessions.merge(used, on=['mouse', 'session'])     # only the sessions the notebooks use
    runs, budget, arrays = [], [], []
    for s in sessions.itertuples():
        r, b, a = session_runs(s.path)
        keys = {k: getattr(s, k) for k in KEYS}
        runs.append(r.assign(**keys))
        budget += [{**keys, **row} for row in b]
        arrays.append(a)
        if verbose:
            n = r.groupby(['definition', 'direction']).size()
            print(f'{s.mouse}-{s.session} ({b[0]["clock"]}): ' + ', '.join(
                f'{DEF_LABEL[d]} {n.get((d, 1), 0)} +y / {n.get((d, -1), 0)} -y' for d in DEFINITIONS))
    out = outputs.output_dir(EXPERIMENT_DIR[experiment], OUT_NAME, about=ABOUT)
    for old in ('runs.csv', 'runs.npz'):                         # the first version's files (Dec 12, 2026)
        (out / old).unlink(missing_ok=True)
    runs = pd.concat(runs, ignore_index=True)
    runs[KEYS + [c for c in runs if c not in KEYS]].to_csv(out / 'runs.csv.gz', index=False)
    budget = pd.DataFrame(budget)
    budget.to_csv(out / 'budget.csv', index=False)
    np.savez_compressed(out / 'maps.npz', **{k: np.array([a[k] for a in arrays]) for k in arrays[0]},
                        mouse=sessions['mouse'].to_numpy(str), session=sessions['session'].to_numpy(str),
                        heading_bins=HEADING_BINS, x_edges=X_EDGES, y_edges=Y_EDGES)
    return runs, budget


def load_runs(experiment='odor'):
    """(runs, budget, arrays) for the analysed sessions. runs: one row per run of either definition; budget: one row per
    session and definition, in seconds; arrays: maps.npz's arrays, with `sessions` (mouse, session, session_num), one
    row per session in their order. session_num is the session's place in the mouse's own sequence (1-10)."""
    d = outputs.output_root(EXPERIMENT_DIR[experiment]) / OUT_NAME
    runs = analysed(pd.read_csv(d / 'runs.csv.gz', dtype={'mouse': str, 'session': str}), experiment)
    budget = analysed(pd.read_csv(d / 'budget.csv', dtype={'mouse': str, 'session': str}), experiment)
    z = np.load(d / 'maps.npz')
    order = pd.DataFrame(dict(mouse=z['mouse'], session=z['session']))
    keys = budget[['mouse', 'session', 'session_num']].drop_duplicates()
    order = order.reset_index().merge(keys, on=['mouse', 'session'])      # analysed sessions, in the file's order
    arrays = {k: z[k][order['index'].to_numpy()] for k in ('maps', 'search_map', 'heading', 'moving_heading', 'align')}
    arrays['sessions'] = order.drop(columns='index')
    for t in (runs, budget):
        t.insert(0, 'experiment', experiment)
    return runs, budget, arrays


if __name__ == '__main__':
    for experiment in sys.argv[1:] or cfg.EVENTS_DIRS:
        build_runs(experiment)
