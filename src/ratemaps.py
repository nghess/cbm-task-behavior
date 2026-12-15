"""Checks on the +y and -y rate maps behind cbm-direction's and cbm-sr's "separate maps": are they normalized by
occupancy correctly, and could the difference between them come from where and how each direction is sampled?

+y and -y runs (runs.py, the two projects' own definitions) sample the arena differently: +y time piles up in the high-y
half, -y time in the low-y half, and most mice keep the two directions in different lanes (cbm-task-behavior notebook
13). A rate map divides spikes by time per bin, so where a direction rarely goes its map is noisy, and where the two
directions pass through a bin at different points of it, a fine place field can read differently on the coarse grid.
This module measures both, unit by unit, with code of its own (no code of cbm-direction or cbm-sr is imported):

  maps       raw rate maps on cbmcore's 129 px grid (7 x 15 bins, ~2.5 cm), spikes / seconds per bin, bins with at
             least MIN_OCC_S seconds (cbmcore.place.PlaceMaps' rule; each map is checked against PlaceMaps.rate_map:
             `maxdiff_cbmcore`). A spike counts at its nearest frame, as in cbmcore.
  r          Pearson correlation of a unit's +y and -y maps over the bins both visited for at least T seconds
             (r for T = MIN_OCC_S; r_T<T> for the other THRESHOLDS). Low r: the two maps differ.
  split      odd and even trials give each direction two maps: r_within (mean of +y odd vs +y even and -y odd vs -y even)
             is how well a direction's map repeats itself; r_across (mean of +y odd vs -y even and +y even vs -y odd)
             compares directions on the same amounts of data, over the bins all four maps visited.
  twins      position-only cells: Poisson spikes on the real frames from a rate that depends on place alone, with a
             gamma gain per run fitted to the unit's own spikes per run (as cbm-sr's null). The rate is the unit's own
             pooled map (both directions) on the fine 43 px grid (~0.85 cm), smoothed as a rate (SMOOTH_BINS), so
             differences in where each direction crosses a coarse bin are in the twins too. Variants (VARIANTS):
               place  the pooled nose map
               speed  the same times the unit's own rate by speed (N_SPEED quantile bins of the run frames)
               body   the pooled map of the body centroid, read at the body (maps stay at the nose)
             r_exp_<v>: r of the twin's noise-free maps (expected spikes / seconds): what sampling alone does to r.
             r_sim_<v>, r_sim_q05_<v>: mean and 5th percentile of r over N_SIM simulated spike trains; p_r_<v>: one-
             sided p that the unit's r is that low (1 + #sim <= r) / (1 + N_SIM).
  B          cm: center along y of the +y map's profile minus the -y map's (a profile is the mean over x of the bins both
             directions visited, in each row along y with at least MIN_ROW_BINS of them, above its own minimum), as
             cbm-sr's dirmap B. B < 0: each direction's firing sits behind the mouse; a cell placed by a point behind the
             nose (the body) gives B > 0. B_exp_<v>, B_sim_<v>: the twins' (noise-free; mean over simulations).
  shifts     r_shift_<ms>: r with every spike moved by <ms> (SHIFTS_MS) before it is placed at its nearest frame, so
             a spike at t takes the position at t + <ms>. A clock offset between ephys and video, or firing that leads
             or lags the mouse's position, would make r peak away from 0.
  points     r_point_<a>: r with position taken at nose + a * (body - nose) (POINTS; 0 the nose, 1 the body centroid,
             < 0 ahead of the nose), the same frames and spikes. A cell placed by another point of the mouse would have
             its +y and -y maps agree at that point.

Units: ob and hc units from load_units (units flagged as a common signal left out), high-SSI by cbm-ssi's ssi.csv
without the ports (ssi_noports >= MIN_SSI, stability_noports >= MIN_STABILITY, n_spikes matching the sorting), as
cbm-direction selects them. Sessions: every x (cbm-odor) or v (cbm-vision) session with units and events on the
ephys clock, less the bad sessions (EXCLUDE).

CONFIGS: cbm-direction's segments and cbm-sr's passes at 2 cm/s (the threshold since Dec 14, 2026), and both again at
3 cm/s, the threshold their saved tables were made with (output/direction_noports_ssi/dir_units.csv,
output/sr_search/sr_dirmap_units.csv), to check against them.

Writes E:/<experiment>/output/task_behavior_ratemaps/:
  units.csv  one row per unit and config (columns above, plus seconds and spikes per direction).
  maps.npz   per row of units.csv: rate maps [row, (real, twin place noise-free, one twin place simulation),
             direction (+y, -y), x bin, y bin] and occupancy in s [row, direction, x bin, y bin], NaN below MIN_OCC_S.

Run from the directory above: `python -m src.ratemaps` (both experiments) or `python -m src.ratemaps odor`.
"""
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.ndimage import gaussian_filter

from cbmcore import arena, load_units, outputs, paths
from cbmcore.place import MIN_OCCUPANCY_S, PlaceMaps, nearest_frame

from . import runs as R

REGIONS = ('ob', 'hc')
MIN_SSI, MIN_STABILITY = 5.0, 0.5         # cbm-direction's high-SSI cut, on ssi.csv's _noports columns
BIN_PX = arena.DEFAULT_BIN_PX             # 129 px, cbmcore's place grid
FINE_BIN_PX = R.SR_BIN_PX                 # 43 px, the twins' rate
SMOOTH_BINS = 1.5                         # Gaussian sd of the twins' rate, in fine bins
MIN_FINE_OCC_S = 0.066                    # a fine bin needs two frames to enter the twins' rate
MIN_COVER = 0.25                          # smoothed share of visited fine bins below which the twin rate is the mean
MIN_OCC_S = MIN_OCCUPANCY_S               # 0.1 s
THRESHOLDS = (0.1, 0.5, 1.0, 2.0)         # s per bin in both directions
MIN_SHARED = 10                           # fewer shared bins: r is NaN
MIN_ROW_BINS = 3                          # a row along y enters a profile with at least this many shared bins
SHIFTS_MS = np.arange(-1000, 1001, 100)   # spike-time shifts of the sweep
POINTS = (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)   # along nose -> body, in nose-body lengths
N_SIM = 100
N_SPEED = 10
CONFIGS = (('direction', 2.0), ('sr', 2.0), ('direction', 3.0), ('sr', 3.0))
VARIANTS = ('place', 'speed', 'body')
TYPES = {'cbm-odor': 'x', 'cbm-vision': 'v'}
EXPERIMENTS = {'odor': 'cbm-odor', 'vision': 'cbm-vision'}
EXCLUDE = {('cbm-odor', '9004', 'x3'), ('cbm-odor', '9003', 'x12'),            # ephys stopped early
           ('cbm-vision', '9009', 'v4'), ('cbm-vision', '9009', 'v5'), ('cbm-vision', '9009', 'v9')}  # cluster_notes
OUT_NAME = 'task_behavior_ratemaps'
ABOUT = ("cbm-task-behavior src/ratemaps.py: checks on cbm-direction's and cbm-sr's +y / -y rate maps (occupancy "
         "normalization against cbmcore, position-only twins), high-SSI ob and hc units, search epoch; read by "
         "14_rate_map_checks.ipynb")


def sessions(experiment):
    """The sessions with units, events on any clock, of the experiment's task type, less EXCLUDE."""
    return [s for s in paths.list_sessions(experiment, regions=REGIONS)
            if s.session_type == TYPES[experiment] and (experiment, s.mouse, s.session) not in EXCLUDE]


def high_units(sess, region):
    """(units, spike_ms) of the region's high-SSI units (ssi.csv _noports, spike counts matching the sorting)."""
    p = sess.exp_dir / f'{region}-stats' / sess.mouse / sess.session / 'ssi.csv'
    if not sess.has_units(region) or not p.exists():
        return pd.DataFrame(), []
    u, spikes = load_units(sess, region)
    s = pd.read_csv(p).rename(columns={'unit_id': 'cluster_id', 'n_spikes': 'n_spikes_ssi'})
    u = u.reset_index().merge(s[['cluster_id', 'n_spikes_ssi', 'ssi_noports', 'stability_noports']], on='cluster_id')
    keep = ((u['n_spikes'] == u['n_spikes_ssi']) & (u['ssi_noports'] >= MIN_SSI)
            & (u['stability_noports'] >= MIN_STABILITY))
    u = u[keep]
    return u.drop(columns=['index', 'n_spikes_ssi']).reset_index(drop=True), [spikes[i] for i in u['index']]


def _frames(t_ms, s):
    """Nearest frame of each spike time within [first frame, last frame]."""
    s = s[(s >= t_ms[0]) & (s <= t_ms[-1])]
    return nearest_frame(s, t_ms)


def frame_counts(t_ms, spike_ms):
    """(n_frames, k) spikes per frame, each spike at its nearest frame within [first frame, last frame]."""
    out = np.zeros((len(t_ms), len(spike_ms)), np.int32)
    for j, s in enumerate(spike_ms):
        s = s[(s >= t_ms[0]) & (s <= t_ms[-1])]
        out[:, j] = np.bincount(nearest_frame(s, t_ms), minlength=len(t_ms))
    return out


def grid(bin_px):
    pm = PlaceMaps([0, 1], [0, 1], [0, 1], bin_px=bin_px)
    return pm.x_edges, pm.y_edges, pm.shape


def smooth_rate(S, O, shape):
    """Rate S / O on the visited bins (O >= MIN_FINE_OCC_S), Gaussian-smoothed as a rate over the visited bins; NaN
    where under MIN_COVER of the bins nearby were visited."""
    v = O >= MIN_FINE_OCC_S
    r = np.where(v, S / np.where(v, O, 1.0), 0.0).reshape(shape)
    den = gaussian_filter(v.astype(float).reshape(shape), SMOOTH_BINS, mode='constant')
    with np.errstate(invalid='ignore', divide='ignore'):
        out = gaussian_filter(r, SMOOTH_BINS, mode='constant') / den
    return np.where(den >= MIN_COVER, out, np.nan).ravel()


def corr(A, B, mask):
    """Pearson r over the bins in mask of A, B (..., n_bins); NaN with fewer than MIN_SHARED bins or a flat map."""
    if mask.sum() < MIN_SHARED:
        return np.full(A.shape[:-1], np.nan)
    a, b = A[..., mask], B[..., mask]
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    den = np.sqrt((a * a).sum(-1) * (b * b).sum(-1))
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, (a * b).sum(-1) / np.where(den > 0, den, 1.0), np.nan)


def center_shift(M, O2, shape):
    """B (cm) of +y and -y maps M (..., 2, n_bins) with occupancy O2 (2, n_bins): profile center of +y minus -y."""
    shared = ((O2[0] >= MIN_OCC_S) & (O2[1] >= MIN_OCC_S)).reshape(shape)
    n = shared.sum(0)                                                    # shared bins per row along y
    G = np.where(shared, np.nan_to_num(M.reshape(M.shape[:-1] + tuple(shape))), 0.0)
    ok = n >= MIN_ROW_BINS
    if ok.sum() < 3:
        return np.full(M.shape[:-2], np.nan)
    P = G.sum(-2)[..., ok] / n[ok]                                       # (..., 2, rows)
    w = P - P.min(-1, keepdims=True)
    _, ye, _ = grid(BIN_PX)
    y_cm = ((ye[:-1] + ye[1:]) / 2 / arena.PX_PER_CM)[ok]
    with np.errstate(invalid='ignore', divide='ignore'):
        c = (w * y_cm).sum(-1) / w.sum(-1)
    return c[..., 0] - c[..., 1]


def rates(S, O, min_occ=MIN_OCC_S):
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(O >= min_occ, S / np.where(O > 0, O, 1.0), np.nan)


def stats(S, O):
    """r at each threshold, r_within and r_across, from spike sums S (..., 4, n_bins) and occupancy O (4, n_bins) of
    the groups (+y even, +y odd, -y even, -y odd trials)."""
    S2 = np.stack([S[..., 0, :] + S[..., 1, :], S[..., 2, :] + S[..., 3, :]], -2)
    O2 = np.stack([O[0] + O[1], O[2] + O[3]])
    M = rates(S2, O2, 0.0)
    out = {}
    for T in THRESHOLDS:
        r = corr(M[..., 0, :], M[..., 1, :], (O2[0] >= T) & (O2[1] >= T))
        out['r' if T == MIN_OCC_S else f'r_T{T:g}'] = r
    M4 = rates(S, O, 0.0)
    m4 = (O >= MIN_OCC_S).all(0)
    out['r_within'] = (corr(M4[..., 0, :], M4[..., 1, :], m4) + corr(M4[..., 2, :], M4[..., 3, :], m4)) / 2
    out['r_across'] = (corr(M4[..., 0, :], M4[..., 3, :], m4) + corr(M4[..., 1, :], M4[..., 2, :], m4)) / 2
    return out


def gain_k(n, E):
    """Shape of a mean-1 gamma gain per run from observed (n) and expected (E) spikes per run (moments; inf if runs
    vary no more than Poisson)."""
    extra = np.sum((n - E) ** 2) - np.sum(E)
    return np.inf if extra <= 0 or not np.sum(E ** 2) > 0 else np.sum(E ** 2) / extra


def twin_rates(c, dt, fine, body, speed_bin, shape):
    """Expected spikes per run frame of each twin variant for one unit's counts c on the run frames."""
    n = c.sum()
    fill = lambda m: np.where(np.isnan(m), np.nanmean(m) if np.isfinite(m).any() else n / dt.sum(), m)
    nb = shape[0] * shape[1]
    ok = fine >= 0
    place = fill(smooth_rate(np.bincount(fine[ok], c[ok], nb), np.bincount(fine[ok], dt[ok], nb), shape))
    lam = {'place': np.where(ok, place[np.clip(fine, 0, None)], np.nanmean(place)) * dt}
    g = np.bincount(speed_bin, c, N_SPEED) / np.maximum(np.bincount(speed_bin, dt, N_SPEED), 1e-9) / (n / dt.sum())
    lam['speed'] = lam['place'] * g[speed_bin]
    ok = body >= 0
    bmap = fill(smooth_rate(np.bincount(body[ok], c[ok], nb), np.bincount(body[ok], dt[ok], nb), shape))
    lam['body'] = np.where(ok, bmap[np.clip(body, 0, None)], np.nanmean(bmap)) * dt
    return {v: l * (n / l.sum()) if l.sum() > 0 else l for v, l in lam.items()}


def config_rows(f, counts, d, min_speed, pm, units, sess, rng_key):
    """Rows (one per unit) and map arrays for definition d."""
    lab, run = f[f'dir_{d}'].to_numpy(), f[f'run_{d}'].to_numpy()
    t_ms = f['t_ms'].to_numpy()
    on = np.flatnonzero(lab != 0)
    xe, ye, shape = grid(BIN_PX)
    nb = shape[0] * shape[1]
    b = arena.bin_index(f['x'].to_numpy()[on], f['y'].to_numpy()[on], xe, ye)
    assert (b >= 0).all()
    fxe, fye, fshape = grid(FINE_BIN_PX)
    fine = arena.bin_index(f['x'].to_numpy()[on], f['y'].to_numpy()[on], fxe, fye)
    body = arena.bin_index(f['bx'].to_numpy()[on], f['by'].to_numpy()[on], fxe, fye)
    sp = f['speed'].to_numpy()[on]
    speed_bin = np.clip(np.searchsorted(np.quantile(sp, np.linspace(0, 1, N_SPEED + 1)[1:-1]), sp, side='right'),
                        0, N_SPEED - 1)
    dt = f['dt'].to_numpy()[on]
    grp = np.where(lab[on] == 1, 0, 2) + (f['trial'].to_numpy()[on] % 2)       # +y even, +y odd, -y even, -y odd
    G = sparse.csr_matrix((np.ones(len(on)), (grp * nb + b, np.arange(len(on)))), shape=(4 * nb, len(on)))
    O = (G @ dt).reshape(4, nb)
    C = counts[on]
    S = np.asarray(G @ C.astype(float)).reshape(4, nb, -1).transpose(2, 0, 1)    # (k, 4, nb)
    real = stats(S, O)
    rid = np.unique(run[on], return_inverse=True)[1]
    point_bins = {}                                         # a -> (direction * nb + bin per run frame, occupancy)
    x, y, bx_, by_ = (f[k].to_numpy()[on] for k in ('x', 'y', 'bx', 'by'))
    for a in POINTS:
        pb_ = arena.bin_index(x + a * (bx_ - x), y + a * (by_ - y), xe, ye)
        pb_ = np.where(pb_ >= 0, np.where(lab[on] == 1, 0, 1) * nb + pb_, -1)
        point_bins[a] = (pb_, np.bincount(pb_[pb_ >= 0], dt[pb_ >= 0], 2 * nb).reshape(2, nb))
    n_runs = rid.max() + 1
    O2 = np.stack([O[0] + O[1], O[2] + O[3]])
    rows, arrays = [], []
    for j, u in units.iterrows():
        c = C[:, j].astype(float)
        rng = np.random.default_rng([*rng_key, int(u['cluster_id']), REGIONS.index(u['region']),
                                     [cf for cf in CONFIGS].index((d, min_speed))])
        mine = [rates(S[j, :2].sum(0), O2[0]), rates(S[j, 2:].sum(0), O2[1]), rates(S[j].sum(0), O.sum(0))]
        ref = [pm.rate_map(u['spike_ms'], frames=m) for m in (lab == 1, lab == -1, lab != 0)]
        same_nan = all(np.array_equal(np.isnan(a), np.isnan(r)) for a, r in zip(mine, ref))
        maxdiff = max(np.nanmax(np.abs(a - r)) if np.isfinite(a).any() else 0.0 for a, r in zip(mine, ref))
        row = dict(experiment=sess.experiment, mouse=sess.mouse, session=sess.session, region=u['region'],
                   cluster_id=int(u['cluster_id']), ssi=u['ssi_noports'], stability=u['stability_noports'],
                   definition=d, min_speed=min_speed, s_plus=O2[0].sum(), s_minus=O2[1].sum(),
                   n_plus=S[j, :2].sum(), n_minus=S[j, 2:].sum(),
                   n_shared=int(((O2[0] >= MIN_OCC_S) & (O2[1] >= MIN_OCC_S)).sum()),
                   maxdiff_cbmcore=maxdiff if same_nan else np.inf)
        row['rate_plus'], row['rate_minus'] = row['n_plus'] / row['s_plus'], row['n_minus'] / row['s_minus']
        row.update({k: v[j] for k, v in real.items()})
        row['B'] = center_shift(np.stack(mine[:2]), O2, shape)
        code = np.full(len(f), -1)
        code[on] = np.where(lab[on] == 1, 0, 1) * nb + b
        Sh = np.stack([np.bincount(code[i][code[i] >= 0], minlength=2 * nb).reshape(2, nb) for i in
                       (_frames(t_ms, u['spike_ms'] + sh) for sh in SHIFTS_MS)])      # (n_shifts, 2, nb)
        Mh = rates(Sh, O2, 0.0)
        rh = corr(Mh[:, 0], Mh[:, 1], (O2[0] >= MIN_OCC_S) & (O2[1] >= MIN_OCC_S))
        row.update({f'r_shift_{sh:+d}': v for sh, v in zip(SHIFTS_MS, rh)})
        for a, (pb, pO) in point_bins.items():
            ok = pb >= 0
            Sp = np.bincount(pb[ok], c[ok], 2 * nb).reshape(2, nb)
            Mp = rates(Sp, pO, 0.0)
            row[f'r_point_{a:g}'] = corr(Mp[0], Mp[1], (pO[0] >= MIN_OCC_S) & (pO[1] >= MIN_OCC_S))
        lam = twin_rates(c, dt, fine, body, speed_bin, fshape)
        k_gain = gain_k(np.bincount(rid, c, n_runs), np.bincount(rid, lam['place'], n_runs))
        row['gain_k'] = k_gain
        gains = np.ones((N_SIM, n_runs)) if not np.isfinite(k_gain) else rng.gamma(k_gain, 1 / k_gain, (N_SIM, n_runs))
        for v in VARIANTS:
            Se = (G @ lam[v]).reshape(4, nb)
            row[f'r_exp_{v}'] = stats(Se[None], O)['r'][0]
            row[f'B_exp_{v}'] = center_shift(np.stack([rates(Se[:2].sum(0), O2[0], 0.0), rates(Se[2:].sum(0), O2[1], 0.0)]), O2, shape)
            sim = rng.poisson(lam[v][None] * gains[:, rid])
            Ss = np.asarray(G @ sim.T.astype(float)).reshape(4, nb, N_SIM).transpose(2, 0, 1)
            st = stats(Ss, O)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                row[f'r_sim_{v}'] = np.nanmean(st['r'])
                row[f'r_sim_q05_{v}'] = np.nanquantile(st['r'], 0.05)
                row[f'r_within_sim_{v}'] = np.nanmean(st['r_within'])
                row[f'r_across_sim_{v}'] = np.nanmean(st['r_across'])
                Ms = np.stack([rates(Ss[:, :2].sum(1), O2[0], 0.0), rates(Ss[:, 2:].sum(1), O2[1], 0.0)], 1)
                row[f'B_sim_{v}'] = np.nanmean(center_shift(Ms, O2, shape))
                if v == 'place':
                    row.update({f'r_T{T:g}_sim_place': np.nanmean(st[f'r_T{T:g}']) for T in THRESHOLDS[1:]})
            null = st['r'][np.isfinite(st['r'])]
            row[f'p_r_{v}'] = (1 + np.sum(null <= row['r'])) / (1 + len(null)) if np.isfinite(row['r']) and len(null) else np.nan
            if v == 'place':
                expm = np.stack([rates(Se[:2].sum(0), O2[0]), rates(Se[2:].sum(0), O2[1])])
                simm = np.stack([rates(Ss[0, :2].sum(0), O2[0]), rates(Ss[0, 2:].sum(0), O2[1])])
        realm = np.stack(mine[:2])
        arrays.append(dict(maps=np.stack([realm, expm, simm]).reshape(3, 2, *shape),
                           occ=np.where(O2 >= MIN_OCC_S, O2, np.nan).reshape(2, *shape)))
        rows.append(row)
    return rows, arrays


def session_checks(sess):
    """(rows, arrays) for one session; empty if it has no high-SSI units or no ephys clock."""
    ev, clock = R.load_session_events(sess.events_file)
    if clock != 'ephys':
        return [], []
    parts = [high_units(sess, r) for r in REGIONS]
    units = pd.concat([u for u, _ in parts], ignore_index=True)
    spikes = [s for _, ss in parts for s in ss]
    if units.empty:
        return [], []
    units['spike_ms'] = spikes
    frames = {ms: R.label_frames(ev, clock, ms) for ms in {ms for _, ms in CONFIGS}}
    t_ms = frames[CONFIGS[0][1]]['t_ms'].to_numpy()
    counts = frame_counts(t_ms, spikes)
    pm = PlaceMaps(t_ms, frames[CONFIGS[0][1]]['x'].to_numpy(), frames[CONFIGS[0][1]]['y'].to_numpy(), bin_px=BIN_PX)
    key = [int(sess.mouse), sum(map(ord, sess.session))]
    rows, arrays = [], []
    for d, ms in CONFIGS:
        r, a = config_rows(frames[ms], counts, d, ms, pm, units, sess, key)
        rows += r
        arrays += a
    return rows, arrays


def _run(sess):
    try:
        out = session_checks(sess)
    except Exception as e:                                       # reported, and the batch goes on
        return sess, [], [], repr(e)
    return sess, *out, None


def build(experiment='odor', processes=8):
    exp = EXPERIMENTS[experiment]
    todo = sessions(exp)
    rows, arrays = [], []
    with Pool(processes) as pool:
        for sess, r, a, err in pool.imap(_run, todo):
            print(f'{sess.mouse}-{sess.session}: ' + (f'FAILED {err}' if err else f'{len(r) // len(CONFIGS)} units'),
                  flush=True)
            rows += r
            arrays += a
    out = outputs.output_dir(exp, OUT_NAME, about=ABOUT, made_by=__file__)     # also right when run from python -c
    pd.DataFrame(rows).to_csv(out / 'units.csv', index=False)
    np.savez_compressed(out / 'maps.npz', **{k: np.array([a[k] for a in arrays]) for k in ('maps', 'occ')})
    return pd.DataFrame(rows)


def load(experiment='odor'):
    """(units, maps, occ): units.csv and maps.npz's arrays, in the same row order."""
    d = outputs.output_root(EXPERIMENTS[experiment]) / OUT_NAME
    z = np.load(d / 'maps.npz')
    return pd.read_csv(d / 'units.csv', dtype={'mouse': str, 'session': str}), z['maps'], z['occ']


if __name__ == '__main__':
    for e in sys.argv[1:] or EXPERIMENTS:
        build(e)
