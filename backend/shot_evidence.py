"""Experimental per-swing observations. No fixture is loaded in this module.
Candidate colour/motion tracking, no synthetic trajectory points. Timing remains
pose-derived until a user manually confirms/overrides contact.
"""
import cv2
import numpy as np
from ball_detector import detect
from review_cues import check_support
from ball_assoc import path_track, infer_events, pred_xy, roi_detect
from ball_contact import detect as contact_detect
from view_eligibility import assessment
from ball_speed import estimate_frames
from observations_2d import analyze as observe_2d

def shortlist(pts):
    small=sorted((p for p in pts if not p.get('large')),
                 key=lambda p:abs(p['hue']-35)+.001*p['area'])[:12]
    large=sorted((p for p in pts if p.get('large')),
                 key=lambda p:p['green_gain']*p['brightness']*p['area'],reverse=True)[:4]
    return small+large


def close_track(local):
    """Only real observations. Reject ambiguity, short runs and slow background motion."""
    runs=[]
    current={}
    for i,pts in sorted(local.items()):
        choices=[p for p in pts if p.get('large')]
        if not choices:continue
        if current:
            j=next(reversed(current))
            prev=current[j]
            def distance(p):
                return np.hypot(p['x']-prev['x'],p['y']-prev['y'])
            links=[p for p in choices if i-j<=2 and .3<p['area']/prev['area']<3.4 and
                   .4<distance(p)/((i-j)*np.sqrt(p['area']))<14]
            if links:
                # Prefer continuity in size and position over saturated glints.
                current[i]=min(links,key=lambda p:abs(np.log(p['area']/prev['area']))+
                               .02*distance(p)/np.sqrt(p['area']))
                continue
            runs.append(current)
        current={i:max(choices,key=lambda p:p['brightness']*p['area'])}
    if current:runs.append(current)
    plausible=[]
    for run in runs:
        if len(run)<5 or len(run)<.75*(max(run)-min(run)+1):continue
        xy=np.array([[p['x'],p['y']] for p in run.values()])
        vel=np.diff(xy,axis=0)/np.diff(list(run))[:,None]
        speed=np.linalg.norm(vel,axis=1)
        if np.median(speed)<np.sqrt(np.median([p['area'] for p in run.values()])):continue
        # Allow two adjacent velocity discontinuities spanning one impact.
        jumps=np.flatnonzero(np.linalg.norm(np.diff(vel,axis=0),axis=1)>
                             .5*np.maximum(speed[:-1],speed[1:]))
        if len(jumps)>1 and jumps[-1]-jumps[0]>1:continue
        if len(speed)-1-len(jumps)<2:continue
        plausible.append(run)
    return plausible[0] if len(plausible)==1 else {}


def associate(local,video,lo,hi):
    near=close_track(local)
    if near:return near
    # Avoid transferring a close-up or cluttered scene to the small-ball
    # tracker, whose ROI extrapolation has a different displacement scale.
    if sum(any(p.get('large') or p.get('crowded') for p in ps) or len(ps)>=6
           for ps in local.values())>=max(3,.2*len(local)):return {}
    small={i:[p for p in ps if not p.get('large') and not p.get('crowded')]
           for i,ps in local.items()}
    if sum(bool(x) for x in small.values())<5:return {}
    pts=path_track(small)
    return recover(video,pts,lo,hi)


class FrameScan:
    """Same source frames and detector as scan(), at most one scan in flight."""
    def __init__(self):
        self.obs = {}
        self.cuts = []
        self.w = self.h = 0
        self.prev = self.thumb = None

    def step(self, i, im):
        self.h, self.w = im.shape[:2]
        thumb = cv2.resize(im, (64,36))
        if self.thumb is not None and np.mean(cv2.absdiff(thumb, self.thumb)) > 42:
            self.cuts.append(i)
            self.prev = None
        self.thumb = thumb
        self.obs[i] = shortlist(detect(im, self.prev))
        self.prev = im

    def result(self):
        self.prev = self.thumb = None
        return self.obs, self.w, self.h, self.cuts


def scan(video, n):
    scanner = FrameScan()
    cap=cv2.VideoCapture(video)
    try:
        for i in range(n):
            ok, im=cap.read()
            if not ok: break
            scanner.step(i, im)
    finally: cap.release()
    return scanner.result()


def shared_scan(path, pose_extractor):
    """Share source decoding. Crop inference still runs separately and in order.
    Never reuse a partial scan. The caller falls back to scan() on failure.
    """
    import time
    from concurrent.futures import ThreadPoolExecutor
    start = time.monotonic()
    scanner = FrameScan()
    pending = None
    failed = False
    cost = 0.0
    def step(i, frame):
        nonlocal cost
        begin = time.monotonic()
        scanner.step(i, frame)
        cost += time.monotonic()-begin
    def finish():
        nonlocal failed, pending
        if pending is not None:
            try:
                pending.result()
            except Exception:
                failed = True
            pending = None
    def submit(i, frame):
        nonlocal pending, failed
        finish()
        if not failed:
            try:
                pending = worker.submit(step, i, frame)
            except RuntimeError:
                failed = True
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="frame-scan") as worker:
        data = pose_extractor(path, on_source_frame=submit)
        finish()
    timings = data.setdefault("timings", {})
    timings["pose_and_scan_wall_s"] = time.monotonic()-start
    timings["scan_worker_s"] = cost
    complete = not failed and len(scanner.obs) == len(data["frames"])
    timings["shared_decode"] = complete
    return data, scanner.result() if complete else None


def recover(video,pts,lo,hi):
    # Prediction is ROI-search guidance only. A new point requires image evidence.
    if len(pts)<8:return pts
    bounce,contact=infer_events(pts)
    original=dict(pts)
    cap=cv2.VideoCapture(video);cap.set(cv2.CAP_PROP_POS_FRAMES,lo)
    from collections import deque
    buf=deque(maxlen=7)
    def fill(idx,ims,offset):
        local_idx=idx-lo
        if local_idx in original:return
        pred=pred_xy(local_idx,original,bounce,contact)
        if pred is None:return
        j=idx-offset
        if not 0<=j<len(ims) or len(ims)<4:return
        try:
            hit=roi_detect(ims,j,pred)
            if hit is None:hit=roi_detect(ims,j,pred,True)
            if hit is not None:pts[local_idx]=hit
        except (ValueError, IndexError):pass
    try:
        for i in range(lo,hi+1):
            ok,im=cap.read()
            if not ok:break
            buf.append(im)
            if i==lo+6:
                for j in range(lo,lo+3):fill(j,list(buf),lo)
            if len(buf)==7:fill(i-3,list(buf),i-6)
        if len(buf)>=4:
            for j in range(max(lo,i-2),i+1):fill(j,list(buf),i-len(buf)+1)
    finally:cap.release()
    return pts

def contact_evidence_matches(e, frame):
    """Manual selection alone must not promote an unsupported event to a score."""
    state=e.get('auto_state',e.get('state'))
    win=e.get('window')
    return bool(state=='supported_candidate' and isinstance(win,(list,tuple)) and len(win)==2
                and frame is not None and win[0]<=frame<=win[1])


def shot_info(sess, seg, pose_contact, manual_contact=None, strict=False):
    lo,hi=seg
    key=(lo,hi,"strict") if strict else (lo,hi)
    cache=sess.setdefault('evidence_cache',{})
    if key not in cache:
        result={'ball_track':[],'contact_evidence':{'state':'not_supported','window':None,'source':'pose_only'},
                'ball_speed_kmh':None,'ball_speed':{'state':'insufficient','reason':'未确认球轨迹与触球位置','kmh_estimate':None}}
        if sess.get('ball_scan') is not None:
            obs,w,h,_=sess['ball_scan']
            # Segment association uses local frame coordinates to avoid penalizing late shots.
            slo,shi=lo,hi
            for shot in ([] if strict else sess.get('swings',[])):
                if (shot['swing_start'],shot['end'])==seg:
                    slo=shot.get('search_lo',lo);shi=shot.get('search_hi',hi);break
            local={i-slo:pts for i,pts in obs.items() if slo<=i<=shi}
            pts=associate(local,sess["video"],slo,shi)
            points=[dict(frame=i+slo,**p) for i,p in sorted(pts.items())]
            result['ball_track']=points if len(points)>=5 else []
            if len(points)>=7 and w>0 and h>0:
                ev=contact_detect({'fps':sess['landmarks']['fps'],'frames':sess['landmarks']['frames'][slo:shi+1]},
                    [dict(p,frame=p['frame']-slo) for p in points],w,h,sess['real_hand'])
                win=ev.get('window')
                if win is not None:
                    ev['window']=[v+slo for v in win]
                    for row in ev.get('candidates',[]): row['frame']+=slo
                    ev['source']='ball_direction_change_near_wrist'
                    b=ev['best']
                    _,turn=infer_events({p["frame"]-slo:p for p in points})
                    # Both ball-direction test and wrist-neighborhood direction test agree.
                    agreement=turn is not None and ev['window'][0]<=turn+slo<=ev['window'][1]
                    center=sum(ev['window'])//2
                    veto=check_support(sess,points,center,lo,hi)
                    ev['support_veto']=veto
                    ev['turn_frame']=turn+slo if turn is not None else None
                    strong=agreement and veto is None and b['turn']>=1.3 and b['wrist_proximity_torso']<=1.2 and max(b['fit_pre_rms'],b['fit_post_rms'])<=8
                    ev['state']='supported_candidate' if strong else 'candidate_needs_visual_confirmation'
                    ev['agrees_with_turn_detector']=bool(agreement)
                    # Candidate only. Existing method does not establish actual racket contact.
                    ev['pose_contact']=pose_contact
                    result['contact_evidence']=ev
        cache[key]=result
    result=dict(cache[key])
    result['contact_evidence']=dict(result['contact_evidence'])
    if manual_contact is not None:
        result['contact_evidence'].update(auto_state=result['contact_evidence'].get('state'),
                                          auto_source=result['contact_evidence'].get('source'),
                                          state='user_selected',selected_frame=manual_contact,source='manual')
    anchor=manual_contact
    if anchor is None:
        win=result['contact_evidence'].get('window')
        if win and result['contact_evidence'].get('state')=='supported_candidate':anchor=sum(win)//2
    result['contact_evidence']['independent_match']=contact_evidence_matches(result['contact_evidence'],anchor)
    # A diameter assumption and playback timing are not court calibration.
    # Keep the original estimator as a research tool, never publish uncalibrated units.
    result['ball_speed']={'state':'uncalibrated','kmh_estimate':None,
        'reason':'缺少场地尺度、球所在平面和真实录制时间的联合标定，无法估计实际球速。'}
    result['ball_speed_kmh']=None
    result['view_evidence']=assessment({'frames':sess['landmarks']['frames'][lo:hi+1]},
        sess['view'],sum(lo<=p['frame']<=hi for p in result['ball_track']),0,result['contact_evidence']['independent_match'],False,hand=sess['real_hand'])
    _,w,h,_=sess.get('ball_scan') or ({},0,0,[])
    if not w or not h:
        cap=cv2.VideoCapture(sess['video']); w=int(cap.get(3)); h=int(cap.get(4)); cap.release()
    result['observations_2d']=observe_2d(sess['landmarks'],lo,hi,w,h,sess['real_hand'],anchor if result['contact_evidence']['independent_match'] else None)
    result['score_state']='reference_only_pending_view_validation'
    result['ball_track_note']='图像候选点；未人工确认，不补线，非真实三维坐标'
    return result

def replay(sess):
    """Compact replay data in original source pixel coordinates, no interpolated points."""
    if 'replay' in sess: return sess['replay']
    obs,w,h,_=sess.get('ball_scan') or ({},0,0,[])
    if not w or not h:
        cap=cv2.VideoCapture(sess['video']); w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); cap.release()
    balls={}; conflict=set()
    for s in sess['swings']:
        e=shot_info(sess,(s['swing_start'],s['end']),s['contact'])
        for p in e['ball_track']:
            i=p['frame']; xy=[round(p['x'],1),round(p['y'],1)]
            if i in balls and np.linalg.norm(np.array(balls[i])-xy)>3: conflict.add(i)
            else: balls[i]=xy
    connections=[[11,12],[11,13],[13,15],[12,14],[14,16],[11,23],[12,24],[23,24],[23,25],[25,27],[24,26],[26,28],[27,29],[28,30],[27,31],[28,32]]
    frames=[]
    for i,f in enumerate(sess['landmarks']['frames']):
        pts=[None]*33
        if f.get('img'):
            pts=[[round(p[0]*w,1),round(p[1]*h,1)] if p[3]>=.6 and 0<=p[0]<=1 and 0<=p[1]<=1 else None for p in f['img']]
        frames.append({'idx':i,'points':pts,'racket':None,'ball':None if i in conflict else balls.get(i)})
    clock=sess['landmarks'].get('presentation_clock',{})
    r={'presentation_times':clock.get('times'),'clock_state':clock.get('state','unknown'),'fps':sess['landmarks']['fps'],'width':w,'height':h,'frames':frames,'connections':connections,'coordinate_space':'source_pixels','ball_state':'candidate_unreviewed','racket_state':'not_available'}
    sess['replay']=r
    return r

