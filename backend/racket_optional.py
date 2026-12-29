"""R6 optional hoop proposals. Sparse, no interpolation or wrist/box substitutes."""
from pathlib import Path

import cv2 as cv
import numpy as np

import detect_v2
from detect_v2 import RacketDetector, NanoDetCompatible
from racket_geom import body_mask, generate, pick_distinct, refine, score_geom


class _Detector(RacketDetector):
    def __init__(self):
        # Same weights and topology, without changing global OpenCV thread settings.
        self.net = NanoDetCompatible(
            str(Path(detect_v2.__file__).with_name('models') / 'nanodet.onnx'),
            prob_threshold=.35, backend_id=cv.dnn.DNN_BACKEND_OPENCV,
            target_id=cv.dnn.DNN_TARGET_CPU)


def _fit(g, boxes, shape):
    """Necessary spatial tests, cheap enough to run before score_geom."""
    x, y, a, b, ang = g[:, :5].T
    cosine, sine = np.cos(ang), np.sin(ang)
    rx = np.hypot(a*cosine, b*sine)
    ry = np.hypot(a*sine, b*cosine)
    inside = np.zeros(len(g), bool)
    for x0, y0, x1, y1 in boxes:
        inside |= ((x >= x0-4) & (x <= x1+4) & (y >= y0-4) & (y <= y1+4)
                   & (x-.70*rx >= x0-7) & (x+.70*rx <= x1+7)
                   & (y-.70*ry >= y0-7) & (y+.70*ry <= y1+7))
    # Reject truncated contours instead of clipping them to the same border pixel.
    return g[inside & (b/a >= .23) & (x-rx >= 0) & (y-ry >= 0)
             & (x+rx <= shape[1]-1) & (y+ry <= shape[0]-1)]


def _supported(s):
    return s[(s[:, 7] >= .35) & (s[:, 11] < .5) & (s[:, 6] >= .60)
             & (s[:, 8] <= .35) & (s[:, 9] >= .25) & (s[:, 10] >= .40)
             & (s[:, 5] >= .67)]


def _visible_rim(im, q):
    """Reject clutter: at 64 rim positions require a strong image gradient
    aligned with the projected ellipse normal within +/-2 working pixels.
    Require at least 3/4 overall and at least half in each quadrant.
    """
    x,y,a,b,t = q[:5]
    r = int(np.ceil(a))+5
    x0,y0 = max(0,int(x)-r), max(0,int(y)-r)
    gray = cv.cvtColor(im[y0:int(y)+r+1,x0:int(x)+r+1], cv.COLOR_BGR2GRAY)
    gx = cv.Sobel(gray,cv.CV_32F,1,0)
    gy = cv.Sobel(gray,cv.CV_32F,0,1)
    phi = np.arange(64)*(np.pi/32.)
    u,v = np.cos(phi),np.sin(phi)
    c,s = np.cos(t),np.sin(t)
    nx,ny = c*u/a-s*v/b, s*u/a+c*v/b
    length = np.hypot(nx,ny)
    nx,ny = nx/length,ny/length
    px,py = x-x0+c*a*u-s*b*v, y-y0+s*a*u+c*b*v
    d = np.arange(-2.,3.)[:,None]
    ix,iy = np.rint(px+d*nx).astype(int), np.rint(py+d*ny).astype(int)
    if ix.min()<0 or iy.min()<0 or ix.max()>=gray.shape[1] or iy.max()>=gray.shape[0]:
        return False
    dx,dy = gx[iy,ix],gy[iy,ix]
    mag = np.hypot(dx,dy)
    normal = abs(dx*nx+dy*ny)
    good = np.where(normal>.85*mag,normal,0.).max(0)
    support=(good>100)
    return support.mean() >= .75 and support.reshape(4,-1).mean(1).min() >= .5


def _hoop(im, bg, a, wrist, T, det):
    boxes = []
    for p in det._infer(im):
        b = np.asarray(p['bbox'])
        if (.18*T <= max(b[2:]-b[:2]) <= 2*T
                and np.linalg.norm((b[:2]+b[2:])/2-wrist) < 1.5*T):
            boxes.append(b)
    if not boxes:
        return
    g = _fit(generate(wrist, T), boxes, im.shape)
    if not len(g):
        return
    diff = np.max(cv.absdiff(bg, im), axis=2)
    edges = cv.Canny(im, 32, 75)
    mask = cv.dilate((diff > 15).astype('uint8')*255, np.ones((3,3), np.uint8))
    dt = cv.distanceTransform(255-cv.bitwise_and(edges, mask), cv.DIST_L2, 3)
    body = body_mask(a, dt.shape, T)
    g = _supported(score_geom(g, dt, body, wrist, T, diff))
    if not len(g):
        return
    fine = refine(pick_distinct(g, 10, 5), dt, body, wrist, T, diff)
    both = np.vstack([g, _supported(_fit(fine, boxes, im.shape))])
    q = both[np.argmax(both[:, 5])]
    if _visible_rim(im, q):
        return q


def _read(cap, lo, hi, keep, crop, scale):
    x, y, x1, y1 = crop
    # At most one seek per pass. A failed seek must not relabel a different frame.
    if lo and (not cap.set(cv.CAP_PROP_POS_FRAMES, lo)
               or abs(cap.get(cv.CAP_PROP_POS_FRAMES) - lo) > .5):
        return
    for i in range(lo, hi+1):
        if not cap.grab():
            break
        if i not in keep:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            continue
        roi = frame[y:y1, x:x1]
        if scale < 1:
            # Explicit fx/fy retain a single isotropic pixel-center transform.
            roi = cv.resize(roi, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
        else:
            roi = roi.copy()
        yield i, roi


def _work(cap, source, lo, hi, wrist_ix, stride, focus=None):
    size = np.array([int(cap.get(3)), int(cap.get(4))])
    if min(size) < 2:
        return {'state':'unreadable_video', 'points':[]}
    poses, pts = {}, []
    for i in range(lo, hi+1):
        a = np.array(source[i].get('img'), dtype=float)
        if a.ndim != 2 or a.shape[0] < 29 or a.shape[1] < 4 or not np.isfinite(a).all():
            continue
        a[:, :2] *= size
        pts.extend(a[a[:, 3] > .5, :2])
        if (focus is None or i==focus) and (i-lo) % stride == 0 and a[wrist_ix, 3] >= .45:
            poses[i] = a
    if len(pts) < 30 or not poses:
        return {'state':'insufficient_pose', 'points':[]}
    a, b = np.percentile(pts, [1,99], axis=0)
    margin = .55 * (b[1]-a[1])
    origin = np.maximum(0, np.floor(a-margin).astype(int))
    end = np.minimum(size, np.ceil(b+margin).astype(int))
    if min(end-origin) < 20:
        return {'state':'insufficient_pose', 'points':[]}
    scale = min(1., 640./max(end-origin))
    crop = [int(x) for x in (*origin, *end)]
    samples = set(np.linspace(lo, hi, min(19, hi-lo+1), dtype=int))
    # Retain small clips in memory once. Dense replay uses two linear passes.
    cache = len(poses) <= 52
    frames = dict(_read(cap, lo, hi, samples.union(poses) if cache else samples, crop, scale))
    refs = [frames[i] for i in samples if i in frames]
    if len(refs) < 5:
        return {'state':'insufficient_background', 'points':[]}
    bg = np.median(np.stack(refs), axis=0, overwrite_input=True).astype(np.uint8)
    if cache:
        iterator = ((i, frames[i]) for i in poses if i in frames)
    else:
        iterator = _read(cap, lo, hi, poses, crop, scale)
    det, result, attempted = _Detector(), [], 0
    for i, im in iterator:
        a = poses[i]
        a[:, :2] = (a[:, :2]-origin+.5)*scale-.5
        wrist = a[wrist_ix, :2]
        T = np.linalg.norm(a[[11,12],:2].mean(0)-a[[23,24],:2].mean(0))
        if T < 20 or np.any(wrist < 0) or np.any(wrist >= im.shape[1::-1]):
            continue
        attempted += 1
        q = _hoop(im, bg, a, wrist, T, det)
        if q is None:
            continue
        x, y = (q[:2]+.5)/scale-.5+origin
        result.append({'frame':i, 'x':float(x), 'y':float(y),
                       'axes':(q[2:4]/scale).tolist(), 'angle_rad':float(q[4]),
                       'score':float(q[5]), 'state':'image_supported_hoop_candidate'})
    return {'state':'sparse_unreviewed_candidates' if result else 'insufficient_geometry',
            'points':result, 'stride':stride, 'attempted':attempted,
            'roi':crop, 'scale':float(scale),
            'note':f'每{stride}帧搜索。仅保留语义区域与椭圆同时支持的拍框候选，候选未经人工核实，未检出帧留空。'}


def search(sess, shot, stride=3, focus=None):
    if sess.get('view') not in ('side_hitting_arm','front_oblique_45'):
        return {'state':'needs_standard_side_view', 'points':[]}
    source = sess['landmarks']['frames']
    lo, hi, stride = int(shot['swing_start']), int(shot['end']), int(stride)
    if not 0 <= lo <= hi < len(source) or stride < 1:
        return {'state':'invalid_segment', 'points':[]}
    if sess.get('real_hand') not in ('L','R'):
        return {'state':'insufficient_pose', 'points':[]}
    cap = cv.VideoCapture(sess['video'])
    try:
        return _work(cap, source, lo, hi, 16 if sess['real_hand']=='R' else 15, stride, focus)
    finally:
        cap.release()

