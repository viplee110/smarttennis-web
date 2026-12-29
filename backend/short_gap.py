"""R13 experimental, estimate-only repair for isolated *pose* gaps.

repair(lm, hand, bounds) returns a private copy for motion_estimate and a ledger.
Never use this copy for raw evidence, strict scoring, ball/racket/contact, or
visualization of observed points. Only pass one inclusive shot interval. If the
caller has phase boundaries, phase_cuts lists the first frame of each new phase.
All decisions use unmodified measured supports. No chaining or extrapolation.
"""
from copy import deepcopy
import math
import numpy as np
from scipy.interpolate import PchipInterpolator

CORE = (11, 12, 23, 24)
EDGES = {11:(12,23), 12:(11,24), 23:(24,11), 24:(23,12),
         13:(11,15), 14:(12,16), 15:(13,), 16:(14,)}
NORM = np.linalg.norm


def _observed(frame, j, vis=.6):
    if j in frame.get('estimated_joints', ()):
        return False
    try:
        p, w = frame['img'][j], frame['world'][j]
        return (vis <= p[3] <= 1 and 0 <= p[0] <= 1 and 0 <= p[1] <= 1
                and math.isfinite(p[2]) and len(w) >= 3
                and all(math.isfinite(x) for x in w[:3]))
    except (KeyError, TypeError, IndexError):
        return False


def _curves(t, points, at):
    """Both methods use the identical grid. Linear uses the two inner samples."""
    u = (at-t[1])/(t[2]-t[1])
    linear = points[1] + u[:, None]*(points[2]-points[1])
    cubic = PchipInterpolator(t, points, axis=0, extrapolate=False)(at)
    return linear, cubic


def _smooth(p, dt, scale, arm, world):
    # Local guards on secants and all steps, in torso lengths per second.
    # Limits are engineering vetoes on discontinuities, not coaching norms.
    v = np.diff(p, axis=0) / (dt[:,None] * scale)
    speed = NORM(v, axis=1)
    acc = NORM(np.diff(v, axis=0), axis=1) * 2/(dt[1:] + dt[:-1])
    max_v, max_a = (26., 520.) if arm else (9., 190.)
    if not (np.all(speed <= max_v) and np.all(acc <= max_a)):
        return False
    # Do not infer a fast transit from stationary samples or reverse direction.
    # Tiny motions below the jitter floor carry no usable heading.
    chord = (p[-2] - p[1]) / scale
    length = NORM(chord)
    floor = .015 if world else .009
    adjacent = np.diff(p, axis=0)[[0,-1]] / scale
    if length <= floor:
        return bool(max(NORM(adjacent, axis=1)) <= 2*floor)
    if length > 3*floor and min(NORM(adjacent, axis=1)) < floor/4:
        return False
    for side in adjacent:
        if NORM(side) > floor/4 and side @ chord <= 0:
            return False
    return True


def _trial(fs, times, a, b, j, cuts):
    # Missing [a,b), raw supports at a-2, a-1, b, b+1.
    ids = [a-2, a-1, b, b+1]
    span = range(a-2, b+2)
    if any(a-2 < k <= b+1 for k in cuts):
        return
    if any(fs[k].get('frame', k) != k for k in span):
        return
    for key in ('shot_id', 'phase', 'phase_id', 'track_id'):
        if any(fs[k].get(key) != fs[a-2].get(key) for k in span):
            return
    if any(not _observed(fs[k],j,.7) for k in ids):
        return
    if any(not fs[k].get('img') or not fs[k].get('world') or
           len(fs[k]['img']) <= j or len(fs[k]['world']) <= j for k in range(a,b)):
        return
    # A second missing core joint or an absent bone anchor is not a small hole.
    anchors = (set(CORE) | set(EDGES[j])) - {j}
    if any(not _observed(fs[k], h) for h in anchors for k in span):
        return
    t = times[ids]
    dt = np.diff(times[a-2:b+2])
    if min(dt) <= 0 or max(dt) > 1.2*min(dt) or t[2]-t[1] > .075:
        return
    ims = np.array([[fs[k]['img'][h][:3] for h in CORE] for k in ids])
    ws = np.array([[fs[k]['world'][h][:3] for h in CORE] for k in ids])
    sy = np.mean(ims[:,2:,1]-ims[:,:2,1], axis=1)
    sw = NORM(np.mean(ws[:,2:]-ws[:,:2],axis=1),axis=1)
    if min(sy) < .045 or min(sw) < .15 or max(sw) > 1:
        return
    if max(sy) > 1.25*min(sy) or max(sw) > 1.25*min(sw):
        return
    h, scale = np.median(sy), np.median(sw)
    p = np.array([fs[k]['img'][j][:3]+fs[k]['world'][j][:3] for k in ids],float)
    linear, cubic = _curves(t,p,times[a:b])
    if not np.isfinite(cubic).all() or np.any((cubic[:,:2]<0)|(cubic[:,:2]>1)):
        return
    seq = np.vstack((p[:2],cubic,p[2:]))
    for sl, unit, world in ((slice(0,2),h,False),(slice(3,6),scale,True)):
        if max(NORM((linear-cubic)[:,sl],axis=1)) > .04*unit:
            return
        if not _smooth(seq[:,sl],dt,unit,j not in CORE,world):
            return
    # Bone lengths are in the pose model's coordinates, not measurements.
    for end in EDGES[j]:
        nb = np.array([fs[k]['world'][end][:3] for k in span])
        dist = NORM(seq[:,3:]-nb,axis=1)
        support = dist[[0,1,-2,-1]]
        radius = np.median(support)
        if not (.15*scale < radius < 1.5*scale) or min(support) < .75*max(support):
            return
        if np.any(np.abs(dist[2:-2]/radius-1) > .18):
            return
    return ids, cubic


def repair(lm, hand, bounds):
    """Return (coarse-only deepcopy, fills); frame indices are absolute, zero based."""
    out = deepcopy(lm)
    fills = []
    fs = lm.get('frames', [])
    if hand not in ('L','R') or not isinstance(bounds,(tuple,list)) or len(bounds)!=2:
        return out, fills
    lo, hi = bounds
    if not all(isinstance(k,(int,np.integer)) for k in bounds) or not 0<=lo<hi<len(fs):
        return out, fills
    lo, hi = int(lo), int(hi)
    clock = lm.get('presentation_clock') or {}
    if clock.get('state') != 'uniform' or lm.get('hand_conflict'):
        return out, fills
    fps = float(lm.get('fps') or 0)
    times = np.asarray(clock.get('times'),float)
    if not 25<=fps<=240 or times.shape!=(len(fs),):
        return out, fills
    dt = np.diff(times[lo:hi+1])
    if not np.isfinite(dt).all() or np.max(np.abs(dt*fps-1)) > .18:
        return out, fills
    cuts = lm.get('phase_cuts',())
    if not isinstance(cuts,(list,tuple,set)) or not all(isinstance(k,(int,np.integer)) for k in cuts):
        return out, fills
    joints = CORE + ((14,16) if hand=='R' else (13,15))
    bad = {k: [j for j in joints if not _observed(fs[k], j)] for k in range(lo,hi+1)}
    for j in joints:
        k = lo
        while k<=hi:
            if j not in bad[k]:
                k += 1
                continue
            a = k
            while k<=hi and j in bad[k]:
                k += 1
            b = k
            if a-2 < lo or b+1 > hi or b-a > 2 or (b-a)/fps > .0401:
                continue
            if any(bad[q] != [j] or fs[q].get('estimated_joints') for q in range(a,b)):
                continue
            answer = _trial(fs, times, a, b, j, cuts)
            if answer is None:
                continue
            support, values = answer
            for i, v in enumerate(values,a):
                row = out['frames'][i]
                # Existing coarse-only coverage reads column 3. This sentinel is
                # eligibility, NOT a detector confidence. Keep provenance explicit.
                row['img'][j] = v[:3].tolist()+[.6]
                row['world'][j] = v[3:].tolist()
                row.setdefault('estimated_joints',[]).append(j)
                fills.append(dict(frame=i,joint=j,method='pchip',support=support.copy(),
                                  confidence='estimated',observed=False,coarse_only=True))
    return out, sorted(fills,key=lambda e:(e['frame'],e['joint']))

