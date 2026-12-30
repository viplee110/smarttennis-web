"""Optional 2-D racket replay. No landmarks, contacts or scoring data are modified."""
from __future__ import annotations

import math
import cv2 as cv
import numpy as np

from racket_optional import _Detector
from racket_geom import body_mask

PHI = np.arange(48, dtype=np.float32) * (2 * np.pi / 48)
U, V = np.cos(PHI), np.sin(PHI)


def _hand(a, right):
    wrist = 16 if right else 15
    fingers = a[[wrist+2, wrist+4, wrist+6]]
    good = fingers[:, 3] >= .55
    if good.sum() < 2 or a[wrist, 3] < .60:
        return a[wrist, :2], False
    return fingers[good, :2].mean(0), True


def _ellipses(gray, hand, t, roi):
    # Local contours at two contrasts and both sides of the rim. Fit the
    # inner boundary even if the throat connects to the outer boundary.
    k = max(5, int(round(.12*t)) | 1)
    dark = cv.morphologyEx(gray, cv.MORPH_BLACKHAT, cv.getStructuringElement(cv.MORPH_ELLIPSE,(k,k)))
    candidates = []
    rad = max(3, round(t*.045)|1)
    masks=[cv.Canny(gray,30,74),cv.inRange(dark,13,255),cv.inRange(dark,28,255),cv.Canny(roi,24,55)]
    # Coloured strings may be easier to separate from a patterned wall
    # than the black rim. No per-clip hue or court coordinates are used.
    for channel in cv.split(cv.cvtColor(roi,cv.COLOR_BGR2YCrCb))[1:]:
        residual=cv.absdiff(channel,cv.blur(channel,(int(t)|1,int(t)|1)))
        masks.append(cv.inRange(residual,13,255))
    for kind,binary in enumerate(masks):
        binary = cv.morphologyEx(binary, cv.MORPH_CLOSE, np.ones((rad,rad),np.uint8))
        for cnt in cv.findContours(binary, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)[0]:
            if len(cnt) < max(8,.63*t) or len(cnt)>5*t:
                continue
            x,y,w,h = cv.boundingRect(cnt)
            if not .31*t < max(w,h) < 1.08*t or min(w,h)<.08*t:
                continue
            (x,y),(small,big),ang = cv.fitEllipse(cnt)
            a,b = big/2,small/2
            dx,dy = x-hand[0],y-hand[1]
            r=math.hypot(dx,dy)
            if not (.22*t<a<.48*t and .057*t<b<.38*t and .39*t<r<1.45*t and r>1.12*a):
                continue
            angle=math.radians(ang-90)
            align=abs(math.cos(angle)*dx+math.sin(angle)*dy)/r
            if align < .68 and b/a < .72:
                continue
            if abs(cv.contourArea(cnt))/(math.pi*a*b) < .46:
                continue
            candidates.append([x,y,a,b,angle,kind])
    return np.asarray(candidates,dtype=np.float32)


def _evaluate(gray, g, t, a, hand, boxes, roi):
    if not len(g):
        return []
    x,y,ra,rb,angle = [v[:,None] for v in g[:,:5].T]
    c,s=np.cos(angle),np.sin(angle)
    px=x+ra*c*U-rb*s*V
    py=y+ra*s*U+rb*c*V
    nx=c*U/ra-s*V/rb
    ny=s*U/ra+c*V/rb
    norm=np.hypot(nx,ny)
    nx/=norm
    ny/=norm
    H,W=gray.shape
    valid=((px>5)&(px<W-6)&(py>5)&(py<H-6)).mean(1)>.97
    # A dark, narrow ridge should have lighter pixels on both sides of
    # its local normal. Do not accept a single contour on a sleeve or wall.
    def sample(off):
        return cv.remap(gray,px+nx*off,py+ny*off,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE).astype(np.float32)
    step=np.float32(max(.8,t*.017))
    dark=np.minimum.reduce([sample(k*step) for k in [-2,-1,0,1,2]])
    outer=np.maximum(sample(4*step),sample(5*step))
    inner=np.maximum(sample(-4*step),sample(-5*step))
    ridge=np.minimum(outer,inner)-dark
    support=(ridge>9).mean(1)
    worst=(ridge>7).reshape(-1,4,12).mean(2).min(1)
    contrast=np.clip(ridge/40,0,1).mean(1)
    body=body_mask(a,gray.shape,t)
    overlap=(body[np.clip(np.rint(py).astype(int),0,H-1),np.clip(np.rint(px).astype(int),0,W-1)]>0).mean(1)
    def colour(f):
        return cv.remap(roi,x+(px-x)*f,y+(py-y)*f,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE).astype(np.float32)
    inside=colour(.61)
    outer=colour(1.32)
    hue=inside-outer
    chroma=(hue.max(2)-hue.min(2)>27).mean(1)
    distinct=(np.mean(abs(inside-inside.mean(1,keepdims=True)),axis=(1,2))<18)
    colour_ok=(chroma>.63)&distinct&(g[:,5]>=4)
    out=[]
    for j in np.where(valid & (((support>.40) & (worst>=.08))| (colour_ok & (support>.26))))[0]:
        q=g[j]
        pt=q[:2]
        masked=bool(body[round(q[1]),round(q[0])] or overlap[j]>=.55)
        r=np.linalg.norm(pt-hand)
        u=(pt-hand)/r
        v=np.array([-u[1],u[0]])
        # Only infer a grip if an image edge connects the hand to the throat.
        line=hand[:,None]+u[:,None]*np.linspace(.07*t,r-.82*q[2],15)
        sample_xy=line[:,None,:]+v[:,None,None]*np.linspace(-.105*t,.105*t,13)[None,:,None]
        ix,iy=np.rint(sample_xy).astype(int)
        shaft=(np.ptp(gray[np.clip(iy,0,H-1),np.clip(ix,0,W-1)],axis=0)>23).mean()
        sem=any(b[0]-.05*t<=pt[0]<=b[2]+.05*t and b[1]-.05*t<=pt[1]<=b[3]+.05*t for b in boxes)
        size_penalty=max(0.,abs(q[2]/t-.328)-.055)
        score=.17*colour_ok[j]+.41*support[j]+.24*contrast[j]+.13*worst[j]+.17*shaft+.12*sem-.25*overlap[j]-.8*size_penalty
        if masked:
            # Body edges must never seed a track. Keep strong rim observations
            # separately, for a short crossing bracketed by clear observations.
            score+=.25*overlap[j]
            if shaft<.75 or score<.60:continue
        out.append(dict(pt=pt,axes=q[2:4],score=float(score),sem=sem,shaft=float(shaft),masked=masked))
    return sorted(out,key=lambda z:(z["masked"],-z["score"]))[:8]


def _observe(frame, lm, right, det, use_detector, patch=None):
    H,W=frame.shape[:2]
    a=np.array(lm.get("img"),dtype=float)
    if a.shape!=(33,4) or not np.isfinite(a).all():
        return []
    a[:,:2]*=[W,H]
    wrist=16 if right else 15
    if a[wrist,3]<.43 or a[[11,12,23,24],3].mean()<.5:return []
    t=np.linalg.norm(a[[11,12],:2].mean(0)-a[[23,24],:2].mean(0))
    if not 19<=t<=max(W,H)*.58:return []
    hand,visible=_hand(a,right)
    if not 0<=hand[0]<W or not 0<=hand[1]<H:return []
    origin=np.maximum(0,np.floor(hand-1.94*t).astype(int))
    end=np.minimum([W,H],np.ceil(hand+1.94*t).astype(int))
    roi=frame[origin[1]:end[1],origin[0]:end[0]]
    scale=min(1.,82./t)
    if scale<1:roi=cv.resize(roi,None,fx=scale,fy=scale,interpolation=cv.INTER_AREA)
    hand=(hand-origin+.5)*scale-.5
    a[:,:2]=(a[:,:2]-origin+.5)*scale-.5
    t*=scale
    boxes=[]
    if use_detector:
        for box in det._infer(roi):
            b=box["bbox"]
            if .32*t<max(b[2]-b[0],b[3]-b[1])<2*t:boxes.append(b)
    gray=cv.cvtColor(roi,cv.COLOR_BGR2GRAY)
    if patch is not None:
        patch.update(gray=gray,origin=origin,scale=scale,hand=hand,t=t)
    raw=_evaluate(gray,_ellipses(gray,hand,t,roi),t,a,hand,boxes,roi)
    torso=cv.convexHull(a[[11,12,23,24],:2].astype(np.float32))
    visible = (visible and cv.pointPolygonTest(torso,tuple(map(float,hand)),True)<-.025*t
               and np.linalg.norm(hand-a[wrist,:2])<.35*t)
    for r in raw:
        d=np.linalg.norm(r['pt']-hand)
        grip=visible and r['shaft']>=.54 and .49*t<=d<=1.35*t and a[wrist,3]>=.75
        r['pt']=(r['pt']+.5)/scale-.5+origin
        r['grip']=(hand+.5)/scale-.5+origin if grip else None
        r['t']=float(t/scale)
        r['axes']=r['axes']/scale
    return raw


def _similar(a,b,dt):
    scale=min(a["t"],b["t"])
    distance=np.linalg.norm(a["pt"]-b["pt"])/scale
    ratio=a["axes"][0]/b["axes"][0]
    return (0 < dt <= .106 and .63 < ratio < 1.58
            and distance < min(1.30,.10+20*dt))


def _select(rows, ts):
    """Use agreement on different frames, not repeated fits of the same rim."""
    chosen={}
    for i,qs in rows.items():
        best=0.
        for q in qs:
            if q["score"]<.48 or (not q["sem"] and q["shaft"]<.4):
                continue
            neighbors=[]
            for j in range(i-3,i+4):
                if j==i:continue
                match=next((x for x in rows.get(j,[]) if x['score']>=.50
                            and _similar(q,x,abs(ts[j]-ts[i]))),None)
                if match is not None:neighbors.append(match)
            if not neighbors:continue
            anchor=q['sem'] or any(x['sem'] for x in neighbors)
            peak=max(x['score'] for x in [q]+neighbors)
            if not anchor and (peak<.655 or (len(neighbors)<2 and q["score"]<.57)):
                continue
            # A static seam or clothing edge can persist at exactly the same pixel.
            if not anchor and all(np.linalg.norm(x["pt"]-q["pt"])<.025*q["t"] for x in neighbors):
                continue
            weight=q['score']+.085*len(neighbors)+.05*anchor
            if weight>best:
                chosen[i]=q
                best=weight
    return chosen


def _visible_gap(pt,patch):
    """Reject blank, truncated or implausibly distant intermediate regions."""
    if not patch:return False
    gray,t=patch['gray'],patch['t']
    p=(pt-patch['origin']+.5)*patch['scale']-.5
    if not .26*t<np.linalg.norm(p-patch['hand'])<1.55*t:return False
    x,y=np.rint(p).astype(int)
    r=round(t*.39)
    if min(x,y)<r or y+r>=gray.shape[0] or x+r>=gray.shape[1]:return False
    tile=gray[y-r:y+r+1,x-r:x+r+1]
    return np.count_nonzero(cv.Canny(tile,30,78))>t*1.25


def _crossings(chosen, rows, ts):
    """Restore 1–2 actual fitted contours crossing the body silhouette.

    Require visible shaft edges, motion through the silhouette and an unmasked
    exit. Neither the wrist nor a prediction can stand in for a rim observation.
    Rescued points cannot seed a second crossing.
    """
    additions={}
    for i,a in chosen.items():
        if i+1 in chosen or a["shaft"]<.65:
            continue
        for span in (2,3):
            j=i+span
            if j not in rows or any(x in chosen for x in range(i+1,j)):
                continue
            dt=ts[j]-ts[i]
            if not .0<dt<=.106:continue
            for b in ([chosen[j]] if j in chosen else rows[j]):
                if b.get("masked") or b["score"]<.57 or b["shaft"]<.75:continue
                t=min(a["t"],b["t"])
                if not .42*t<np.linalg.norm(a["pt"]-b["pt"])<min(1.65,26*dt)*t:continue
                path={};prev=a
                for f in range(i+1,j+1):
                    r=(ts[f]-ts[i])/dt
                    target=(1-r)*a["pt"]+r*b["pt"]
                    options=[b] if f==j else [p for p in rows[f] if p.get("masked")]
                    q=next((p for p in options if np.linalg.norm(p["pt"]-target)<.21*t
                            and .70<a["axes"][0]/p["axes"][0]<1.43
                            and np.linalg.norm(p["pt"]-prev["pt"])<t*min(1.1,.15+24*(ts[f]-ts[f-1]))),None)
                    if q is None:break
                    path[f]=q
                    prev=q
                if len(path)==span:
                    additions.update(path)
                    break
            if i+1 in additions:break
    return dict(sorted({**additions,**chosen}.items()))


def _resolve(rows, patches, ts):
    clear={i:[p for p in qs if not p.get("masked")][:6] for i,qs in rows.items()}
    chosen=_crossings(_select(clear,ts),rows,ts)
    points=[]
    prev=None
    for i,q in chosen.items():
        if prev is not None:
            a=chosen[prev]
            dt=ts[i]-ts[prev]
            consistent=_similar(a,q,dt)
            if 2<=i-prev<=3 and consistent:
                missing=[]
                for j in range(prev+1,i):
                    ratio=(ts[j]-ts[prev])/dt
                    pt=(1-ratio)*a['pt']+ratio*q['pt']
                    if not 0<ratio<1 or not _visible_gap(pt,patches.get(j)):break
                    missing.append(dict(frame=j,x=round(float(pt[0]),2),y=round(float(pt[1]),2),
                                        source="estimate",grip=None,grip_source=None,anchors=[prev,i]))
                if len(missing)==i-prev-1:points.extend(missing)
            if i-prev==1 and not consistent:
                q=dict(q,split=True)
        grip=q.get("grip")
        points.append(dict(frame=i,x=round(float(q["pt"][0]),2),y=round(float(q["pt"][1]),2),
                           source="rim" if q['sem'] else "visual",
                           grip=None if grip is None else [round(float(x),2) for x in grip],
                           grip_source=None if grip is None else "inferred",
                           body_overlap=bool(q.get("masked")),break_before=bool(q.get("split"))))
        prev=i
    return points


def track(sess,lo,hi,*,full=False):
    """Decode once, with a bounded palm ROI. Never cross cuts or extrapolate."""
    if sess.get('view') not in ('side_hitting_arm','front_oblique_45'):
        return dict(state="needs_standard_side_view",points=[])
    if sess.get("hand_conflict") or sess.get("real_hand") not in ("R","L"):
        return dict(state="check_hand",points=[])
    lm=sess["landmarks"]
    src=lm["frames"]
    n=len(src)
    if not 0<=lo<=hi<n or hi-lo>=360:
        return dict(state="invalid_segment",points=[])
    times=lm.get("presentation_clock",{}).get("times")
    fps=float(lm.get('fps',0))
    if not times or len(times)!=n:
        if not 1<=fps<=240:return dict(state="unknown_clock",points=[])
        times=np.arange(n)/fps
    cuts=set((sess.get("ball_scan") or (None,None,None,[]))[3])
    # Overlap only at internal chunk seams in the whole-video mode.
    start=max(0,lo-6) if full else lo
    end=min(n-1,hi+6) if full else hi
    cap=cv.VideoCapture(sess["video"])
    rows,patches,output={},{},[]
    def flush():
        if rows:
            pts=_resolve(rows,patches,times)
            if pts and (pts[0]["frame"] in cuts or pts[0]["frame"]>start and not 0<times[pts[0]["frame"]]-times[pts[0]["frame"]-1]<.106):pts[0]["break_before"]=True
            output.extend(x for x in pts if lo<=x["frame"]<=hi)
            rows.clear()
            patches.clear()
    try:
        if not cap.isOpened() or (start and (not cap.set(cv.CAP_PROP_POS_FRAMES,start)
                or abs(cap.get(cv.CAP_PROP_POS_FRAMES)-start)>.5)):
            return dict(state="seek_failed",points=[])
        det=_Detector()
        for i in range(start,end+1):
            if i in cuts or (i>start and not 0<times[i]-times[i-1]<.106):
                flush()
            ok,im=cap.read()
            if not ok:
                return dict(state="decode_failed",points=[])
            patches[i]={}
            rows[i]=_observe(im,src[i],sess["real_hand"]=="R",det,i%3==0,patches[i])
        flush()
    finally:
        cap.release()
    return dict(state="ok" if output else "insufficient_geometry",points=output,
                coord_space="pixels",segment=[lo,hi],stride=1,semantic_stride=3,
                estimate_count=sum(p['source']=='estimate' for p in output),
                note="二维拍框中心候选。短缺口按两端和画面证据估算，握持端按手部和拍杆方向推断。")
