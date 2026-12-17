"""Speed and sniff rate nearing a water port against leaving it, for notebook 15.

cbm-direction's RnP GLM with the water ports (cbm-direction notebooks rnp_ports_glm/1-4) gives each port a term for how a
unit's rate differs while the mouse moves toward the port from while it moves away, by distance. Speed and sniff rate are
in that model too, but only as gains that do not depend on place or direction. This module asks whether the behavior
itself differs between nearing and leaving a port: if mice run or sniff differently on the way in than on the way out,
a port term can stand in for speed or sniffing, and the +y / -y maps can differ near the ports for the same reason.

Definitions, as cbm-direction's glm_ports.py (copied, not imported):

  port       the center of the leftmost (left port) or rightmost (right port) bin of the middle row of cbmcore's 129 px
             place grid over arena.PLACE_BOX. The port's own bin (port_bin) is the 129 px bin holding the port as
             cbm-direction's data.PORTS_PX places it; cbm-direction leaves those bins, and frames with a port poked, out
             of every model (`in_port` here).
  distance   from the SLEAP nose to the port, cm.
  toward     the body centroid's velocity (runs.velocity: Gaussian sd 3 frames within stretches without a gap > 100 ms)
             has a positive component along the line from the nose to the port; away otherwise. Only on moving frames
             (centroid speed >= MIN_SPEED, 2 cm/s): on slower frames the heading is noise, and they count as `still`.
  half       whether the nose is below (`low`, y < the port's y) or above (`high`) the ports' row: nearing a port from
             the low end is +y movement, from the high end -y.
  sniff rate sniffs/sec per frame from cbm-sniff's good inhalations (output/sniff/<mouse>/<session>/sniff_params.mat, else
             its Python port's output/sniff_py/.../sniff_params.npy), time-weighted 1 / inhalation interval over the
             frame, intervals implying 1-20 sniffs/sec, defined where they cover half the frame (cbm-direction's
             data.sniff_per_frame). Inhalations are on the ephys clock, so sessions without it have no sniff rate.

Frames: trial >= 1 and the nose inside PLACE_BOX, in cbmcore's search epoch (with the ITI), and for comparison in the
retrieval epoch (target found, on the way to drink), which cbm-direction's models never see.

Port visits (peri): pokes of one port less than MIN_OUT_S apart form one visit. Its start (`poke`, the first poke after at
least MIN_OUT_S without one) and its end (`leave`, the last poke before at least MIN_OUT_S without one) are labeled by the
epoch of the frame before the visit starts: `search` (checking a port during the search, unrewarded) or `retrieval` (going to
drink). Speed (every frame, still ones too) and sniff rate in PERI_BIN_S bins from -PERI_S to +PERI_S around each.

Writes E:/<experiment>/output/task_behavior_ports/:
  profile.csv  per session, epoch, port, half, motion (toward / away / still), in_port and distance bin (DIST_EDGES):
               seconds, speed_sum (speed x dt, cm), sniff_sum (sniff rate x dt over the frames with one) and sniff_s.
  peri.csv     per session, event (poke / leave), epoch before the visit, port and time bin: events, frames, speed_sum,
               sniff_sum, sniff_n.
  sessions.csv one row per session: clock, whether it has a sniff rate, seconds of search and retrieval.

Run from the directory above: `python -m src.port_approach` (both experiments) or `python -m src.port_approach odor`.
Needs cbmcore (the sldata environment).
"""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import scipy.io

from cbmcore import arena, epochs, events, outputs

from . import config as cfg
from . import runs as R
from .trials import analysed, discover_sessions

MIN_SPEED = R.MIN_SPEED                       # 2 cm/s
DIST_EDGES = np.arange(0, 27.5 + 1e-9, 2.5)   # cm; the GLM's port bins are the first 9 (its last holds >= 20 cm)
GLM_MAX_CM = 22.5
SNIFF_HZ = (1.0, 20.0)
MIN_SNIFF_COVER = 0.5
PERI_S, PERI_BIN_S, MIN_OUT_S = 3.0, 0.1, 1.0
EPOCHS = {'search': epochs.SEARCH, 'retrieval': epochs.RETRIEVAL}
PORTS = ('left', 'right')
MOTIONS = ('toward', 'away', 'still')
KEYS = ['mouse', 'session', 'session_type', 'session_num']
OUT_NAME = 'task_behavior_ports'
ABOUT = ("cbm-task-behavior src/port_approach.py: speed and sniff rate nearing a water port against leaving it, by the "
         "nose's distance to the port (cbm-direction's port GLM definitions), search and retrieval epochs, and around port "
         "visits (pokes); read by 15_port_approach.ipynb")


def port_centers():
    """{'left': (x, y), 'right': (x, y)} px: centers of the leftmost and rightmost 129 px bins of the middle row, as
    cbm-direction's glm_ports.port_centers."""
    _, pm = R.in_box([0], [0], R.DIRECTION_BIN_PX)
    xc = (pm.x_edges[:-1] + pm.x_edges[1:]) / 2
    yc = (pm.y_edges[:-1] + pm.y_edges[1:]) / 2
    y = float(yc[len(yc) // 2])
    return {'left': (float(xc[0]), y), 'right': (float(xc[-1]), y)}


def frame_edges(t_ms):
    t = np.asarray(t_ms, float)
    mid = (t[:-1] + t[1:]) / 2
    return np.r_[t[0] - (mid[0] - t[0]), mid, t[-1] + (t[-1] - mid[-1])]


def sniff_per_frame(i_ms, good, t_ms, hz_range=SNIFF_HZ, min_cover=MIN_SNIFF_COVER):
    """Sniff rate (sniffs/sec) per frame from inhalation onsets i_ms and their good flags (cbm-direction's
    data.sniff_per_frame, itself cbm-sr's covar.sniff_per_frame)."""
    i_ms, good, t_ms = np.asarray(i_ms, float), np.asarray(good, bool), np.asarray(t_ms, float)
    dur = np.diff(i_ms)
    with np.errstate(divide='ignore'):
        hz = 1000.0 / dur
    ok = good[:-1] & good[1:] & (hz >= hz_range[0]) & (hz <= hz_range[1])
    edges = frame_edges(t_ms)
    cum_cover = np.r_[0.0, np.cumsum(np.where(ok, dur, 0.0))]
    cum_hz = np.r_[0.0, np.cumsum(np.where(ok, hz * dur, 0.0))]
    cover = np.diff(np.interp(edges, i_ms, cum_cover))
    area = np.diff(np.interp(edges, i_ms, cum_hz))
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(cover >= min_cover * np.diff(edges), area / cover, np.nan)


def sniff_file(experiment, mouse, session):
    root = cfg.DATA_ROOT / R.EXPERIMENT_DIR[experiment] / 'output'
    mat = root / 'sniff' / mouse / session / 'sniff_params.mat'
    return mat if mat.exists() else root / 'sniff_py' / mouse / session / 'sniff_params.npy'


def load_sniff(experiment, mouse, session, t_ms, clock):
    """Sniff rate per frame, or NaN throughout where there is no sniff file or no ephys clock."""
    f = sniff_file(experiment, mouse, session)
    if clock != 'ephys' or not f.exists():
        return np.full(len(t_ms), np.nan)
    p = scipy.io.loadmat(f)['sniff_params'] if f.suffix == '.mat' else np.load(f)
    return sniff_per_frame(p[:, 0], p[:, 2] != 0, t_ms)


def frames(ev, clock, sniff):
    """One row per frame: runs.label_frames' columns plus epoch, sniff, the port covariates of each port (dist_<port> cm,
    motion_<port>, poke_<port>), half and in_port."""
    f = R.label_frames(ev, clock)
    f['epoch'] = epochs.label_epochs(ev)
    f['sniff'] = sniff
    b, _ = R.in_box(f['x'], f['y'], R.DIRECTION_BIN_PX)
    f['bin'] = b
    poke = np.asarray(events.as_bool(ev['poke_left']), bool) | np.asarray(events.as_bool(ev['poke_right']), bool)
    port_bin = {p: int(np.ravel(R.in_box([x], [y], R.DIRECTION_BIN_PX)[0])[0]) for p, (x, y) in R.PORTS_PX.items()}
    f['in_port'] = np.isin(b, list(port_bin.values())) | poke
    moving = np.nan_to_num(f['speed'].to_numpy()) >= MIN_SPEED
    for p, (px, py) in port_centers().items():
        dx, dy = px - f['x'].to_numpy(), py - f['y'].to_numpy()
        d = np.hypot(dx, dy)
        vr = (f['vx'].to_numpy() * dx + f['vy'].to_numpy() * dy) / np.where(d > 0, d, np.nan)
        f[f'dist_{p}'] = d / arena.PX_PER_CM
        f[f'motion_{p}'] = np.where(~moving, 'still', np.where(vr > 0, 'toward', 'away'))
        f[f'poke_{p}'] = np.asarray(events.as_bool(ev[f'poke_{p}']), bool)
    f['half'] = np.where(f['y'].to_numpy() < port_centers()['left'][1], 'low', 'high')
    return f


def profile(f):
    """profile.csv's rows for one session's frames."""
    keep = (f['trial'].to_numpy() >= 1) & (f['bin'].to_numpy() >= 0)
    rows = []
    dt, speed, sniff = f['dt'].to_numpy(), f['speed'].to_numpy(), f['sniff'].to_numpy()
    has = np.isfinite(sniff)
    for ename, code in EPOCHS.items():
        e = keep & (f['epoch'].to_numpy() == code)
        for p in PORTS:
            k = np.digitize(f[f'dist_{p}'].to_numpy(), DIST_EDGES) - 1
            ok = e & (k >= 0) & (k < len(DIST_EDGES) - 1)
            g = pd.DataFrame(dict(half=f['half'], motion=f[f'motion_{p}'], in_port=f['in_port'], dist_bin=k,
                                  seconds=dt, speed_sum=np.nan_to_num(speed) * dt,
                                  sniff_sum=np.where(has, sniff, 0) * dt, sniff_s=np.where(has, dt, 0)))[ok]
            s = g.groupby(['half', 'motion', 'in_port', 'dist_bin'], as_index=False).sum()
            rows.append(s.assign(epoch=ename, port=p))
    return pd.concat(rows, ignore_index=True)


def crossings(inside, t_s, min_out_s=MIN_OUT_S):
    """(entries, exits): frame indices where `inside` turns on after at least min_out_s off, and where it turns off for at
    least min_out_s."""
    ins = np.flatnonzero(inside)
    on = np.flatnonzero(inside[1:] & ~inside[:-1]) + 1
    off = np.flatnonzero(~inside[1:] & inside[:-1]) + 1
    before = np.searchsorted(ins, on) - 1                     # the last inside frame before each entry
    prev_t = np.where(before >= 0, t_s[ins[np.maximum(before, 0)]], -np.inf)
    after = np.searchsorted(ins, off)                          # the first inside frame after each exit
    next_t = np.where(after < len(ins), t_s[ins[np.minimum(after, len(ins) - 1)]], np.inf)
    exits_last_in = t_s[off - 1]
    return on[t_s[on] - prev_t > min_out_s], off[next_t - exits_last_in > min_out_s]


def peri(f):
    """peri.csv's rows for one session's frames."""
    t = (f['t_ms'].to_numpy() - f['t_ms'].iloc[0]) / 1000
    speed, sniff, ep = f['speed'].to_numpy(), f['sniff'].to_numpy(), f['epoch'].to_numpy()
    trial = f['trial'].to_numpy()
    edges = np.arange(-PERI_S, PERI_S + PERI_BIN_S / 2, PERI_BIN_S)
    nb = len(edges) - 1
    rows = []
    for p in PORTS:
        starts, ends = crossings(f[f'poke_{p}'].to_numpy(), t)
        j = np.searchsorted(starts, ends, side='right') - 1              # the visit each end closes
        ends = ends[j >= 0]
        label = {'poke': ep[np.maximum(starts - 1, 0)], 'leave': ep[np.maximum(starts[j[j >= 0]] - 1, 0)]}
        for event, idx in (('poke', starts), ('leave', ends)):
            for ename, code in EPOCHS.items():
                ev = idx[(trial[idx] >= 1) & (label[event] == code)]
                acc = np.zeros((4, nb))
                for i in ev:
                    lo, hi = np.searchsorted(t, t[i] - PERI_S), np.searchsorted(t, t[i] + PERI_S)
                    k = np.digitize(t[lo:hi] - t[i], edges) - 1
                    ok = (k >= 0) & (k < nb)
                    s, n = speed[lo:hi][ok], sniff[lo:hi][ok]
                    acc[0] += np.bincount(k[ok], minlength=nb)
                    acc[1] += np.bincount(k[ok], weights=np.nan_to_num(s), minlength=nb)
                    acc[2] += np.bincount(k[ok], weights=np.nan_to_num(n), minlength=nb)
                    acc[3] += np.bincount(k[ok], weights=np.isfinite(n), minlength=nb)
                rows.append(pd.DataFrame(dict(event=event, epoch=ename, port=p, t_s=(edges[:-1] + edges[1:]) / 2,
                                              events=len(ev), frames=acc[0], speed_sum=acc[1], sniff_sum=acc[2],
                                              sniff_n=acc[3])))
    return pd.concat(rows, ignore_index=True)


def one_session(args):
    """(session, profile rows, peri rows, session row, error) for one session."""
    experiment, s = args
    try:
        ev, clock = R.load_session_events(s['path'])
        t_ms = ev['timestamp_ms' if clock == 'ephys' else 'bonsai_ts'].to_numpy(float)
        sniff = load_sniff(experiment, s['mouse'], s['session'], t_ms, clock)
        f = frames(ev, clock, sniff)
        keys = {k: s[k] for k in KEYS}
        ep = f['epoch'].to_numpy()
        row = dict(**keys, clock=clock, has_sniff=bool(np.isfinite(sniff).any()),
                   search_s=float(f['dt'][ep == epochs.SEARCH].sum()), retrieval_s=float(f['dt'][ep == epochs.RETRIEVAL].sum()))
        return s, profile(f).assign(**keys), peri(f).assign(**keys), row, None
    except Exception as e:                                   # reported, and the batch goes on
        return s, None, None, None, repr(e)


def build(experiment='odor', processes=6):
    sessions = pd.DataFrame(discover_sessions(experiment))
    used = analysed(sessions, experiment)[['mouse', 'session', 'session_num']]
    sessions = sessions.drop(columns='session_num').merge(used, on=['mouse', 'session'])
    todo = [(experiment, s) for s in sessions.to_dict('records')]
    prof, per, rows = [], [], []
    with Pool(processes) as pool:
        for s, p, q, row, err in pool.imap(one_session, todo):
            print(f"{s['mouse']}-{s['session']}: " + (f'FAILED {err}' if err else
                                                      f"{row['clock']}, sniff {'yes' if row['has_sniff'] else 'no'}"),
                  flush=True)
            if err is None:
                prof.append(p)
                per.append(q)
                rows.append(row)
    out = outputs.output_dir(R.EXPERIMENT_DIR[experiment], OUT_NAME, about=ABOUT, made_by=__file__)
    order = lambda t: t[KEYS + [c for c in t if c not in KEYS]]
    order(pd.concat(prof, ignore_index=True)).to_csv(out / 'profile.csv', index=False)
    order(pd.concat(per, ignore_index=True)).to_csv(out / 'peri.csv', index=False)
    pd.DataFrame(rows).to_csv(out / 'sessions.csv', index=False)


def load(experiment='odor'):
    """(profile, peri, sessions) of the analysed sessions, each with an `experiment` column."""
    d = outputs.output_root(R.EXPERIMENT_DIR[experiment]) / OUT_NAME
    out = []
    for name in ('profile', 'peri', 'sessions'):
        t = pd.read_csv(d / f'{name}.csv', dtype={'mouse': str, 'session': str})
        t.insert(0, 'experiment', experiment)
        out.append(t)
    return tuple(out)


if __name__ == '__main__':
    for e in sys.argv[1:] or cfg.EVENTS_DIRS:
        build(e)
