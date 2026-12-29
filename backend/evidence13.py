"""R13: evidence-limited coarse grades. No changes to strict reporting, detection, or stored raw data."""
import math
from statistics import median
import numpy as np
from short_gap import repair, _observed
from score_gate import coverage
from diagnose import ORDER

VERSION='R13.2-phase-estimate'
CORE=[11,12,23,24]
# Engineering limits for the coarse branch only. Not clinical or coaching cutoffs.
LIMITS=dict(seam_seconds=.15, max_deficit_s=.105, min_extent=.90, max_projection_error=.30,
            max_abs_hip_axis_cos=.6, max_gap_frames=2, min_joint_visibility=.60,
            max_gap_s=.0401, max_fill_fraction=.10, order_radius_frames=1, max_bin_span=1, coarse_anchor_span=2, coarse_min_pre_s=.5, coarse_min_fps=24,
            timing_min_fps=30, turnover_radius_s=.05)

def requested(t,start,fps):
    q=(t-start)/fps
    return t-round(min(3.,max(.7,1.4*q))*fps),t+round(min(1.5,max(.4,.6*q))*fps)

def continuous(fs,a,b,hand,fps):
    if b<=a:return False
    j=16 if hand=='R' else 15
    seg=fs[a:b+1]
    if not all(all(_observed(f,k) for k in CORE+[j]) for f in seg):return False
    x=np.array([f['img'] for f in seg])[:,:,:2]
    sh=x[:,[11,12]].mean(1);hip=x[:,[23,24]].mean(1)
    size=hip[:,1]-sh[:,1]
    if min(size)<.045 or max(size)>1.3*min(size):return False
    for tr,v in ((hip,4.),(sh,6.),(x[:,j],18.)):
        if (np.linalg.norm(np.diff(tr,axis=0),axis=1)*fps>v*np.median(size)).any():return False
    return True

def reserve(sess,result,auto):
    """Only consume unused continuous source frames. Never move the cut, the contact, or the strict gate."""
    lm=sess['landmarks']; fs=lm['frames']; old=list(result['observation_bounds'])
    if (not auto or sess.get('view') not in ('side_hitting_arm','front_oblique_45') or
            lm.get('presentation_clock',{}).get('state')!='uniform'):return old
    c=result['contact'];s=result['motion_start'];fps=float(lm['fps'])
    cur=sess.get('swings',[])
    found=[(i,r) for i,r in enumerate(cur) if not r.get('manual_edited') and
           r.get('swing_start')==s and r.get('initial_segment')==(s,r.get('end')) and
           r.get('search_lo')==old[0] and r.get('search_hi')==old[1] and s<c<r['end']]
    if len(found)!=1:return old
    i,row=found[0]
    cuts=(sess.get('ball_scan') or (0,0,0,[]))[3]
    if sess.get('ball_scan') is None:return old
    lo,hi=old
    floor=max([0]+[k for k in cuts if k<=lo])
    ceil=min([len(fs)-1]+[k-1 for k in cuts if k>hi])
    if i:
        p=cur[i-1];floor=max(floor,p['search_hi']+1,p['end']+1,(p['search_hi']+lo)//2+1)
    if i+1<len(cur):
        p=cur[i+1];ceil=min(ceil,p['search_lo']-1,p['swing_start']-1,(p['search_lo']+hi)//2)
    # Midpoint of the unused interval divides it even when both neighbours request more evidence.
    step=round(fps*LIMITS['seam_seconds'])
    radius=max(1,math.ceil(.05*fps)) if not (result.get('contact_evidence') or {}).get('independent_match') else 1
    need=min(requested(t,s,fps)[0] for t in (c-radius,c,c+radius))
    tail=max(requested(t,s,fps)[1] for t in (c-radius,c,c+radius))
    a=max(need,floor,lo-step);b=min(tail,ceil,hi+step)
    if a<lo and continuous(fs,a,min(lo+2,hi),result['hand'],fps):lo=int(a)
    if b>hi and continuous(fs,max(hi-2,lo),b,result['hand'],fps):hi=int(b)
    return [lo,hi]

def project(w,im,j):
    # The image vertical is not the torso axis. Compare camera-y with camera-y.
    hip=w[[23,24]].mean(0); axis=w[[11,12]].mean(0)-hip
    pelvis=w[24]-w[23]; height=-axis[1]
    dy=(im[23,1]+im[24,1]-im[11,1]-im[12,1])/2
    scale=np.linalg.norm(axis);bw=np.linalg.norm(pelvis)
    if (dy<.045 or scale<.15 or height<.5*scale or not .15*scale<bw<1.4*scale
            or abs(axis@pelvis)>.6*scale*bw):return None
    v=float(((im[23,1]+im[24,1])/2-im[j,1])/dy)
    y=float((hip[1]-w[j,1])/height)
    if not (math.isfinite(v) and math.isfinite(y)):return None
    return v,y

def local_copy(lm,hand,bounds):
    lo,hi=bounds;fs=lm['frames']
    # Never copy an entire recording when a single shot is requested.
    sub={k:lm[k] for k in ['fps','presentation_clock','phase_cuts'] if k in lm}
    sub['frames']=[None]*lo+fs[lo:hi+1]+[None]*(len(fs)-hi-1)
    out,ledger=repair(sub,hand,bounds)
    return ({**lm,'frames':fs[:lo]+out['frames'][lo:hi+1]+fs[hi+1:]},ledger) if ledger else (lm,[])

def compressed(ids):
    out=[]
    for i in ids:
        if not out or i!=out[-1][1]+1:out.append([int(i),int(i)])
        else:out[-1][1]=int(i)
    return out

def length_ok(u,v,t,a,b,fps,full):
    # Partial window, never infer the missing tail. Only on a true recording edge.
    for d,span,edge in [(max(a-u,0),t-u,a==0),(max(v-b,0),v-t,b==full-1)]:
        if d and (not edge or d/fps>LIMITS['max_deficit_s'] or (span-d)<LIMITS['min_extent']*span):return False
    return True

def edge_tests(v,t,a,b,lower,upper):
    # Compare observed result with an equally shortened observation. No padded data.
    x=np.abs(v['xfactor'][:t-a+1])
    h=v['raw']['shoulder']+v['raw']['hip']
    pre=max(a-lower,0);post=max(upper-b,0)
    tests={}
    if pre and 2*pre+2<len(x) and float(np.max(x[:pre+2]))<float(np.max(x[pre+2:])):
        tests[1]=float(np.max(x[pre:]))
    z=h[pre:len(h)-post]
    if len(z)>0 and z.sum()>1e-6 and t-a>pre:
        tests[4]=float(z[:t-a-pre].sum()/z.sum())
    return tests

def provenance(out,raw,hand,ref,ev,old,ledger,windows):
    fs=raw['frames'];c=out['contact'];f=float(raw['fps'])
    pts=(raw.get('presentation_clock')or{}).get('times')
    ts=lambda i: round(float(pts[i]),6) if pts and i<len(pts) else None
    j=16 if hand=='R'else 15
    groups=[CORE+[j-2,j],CORE,CORE+[j],CORE+[j],CORE]
    lo,hi=out['bounds']
    for e in ledger:
        idx=e['frame'];q=e['joint']
        e['time_s']=ts(idx)
        e['observations']=[dict(frame=k,t=ts(k),world=fs[k]['world'][q][:3],image=fs[k]['img'][q])for k in e['support']]
    out['trace']={'version':VERSION,'limits':LIMITS,'base_bounds':list(old),'coarse_bounds':[lo,hi],
        'time_base_frame':lo,'pts_s':[ts(k)for k in range(lo,hi+1)],'fps':f,'contact_frame':c,'contact_pts':ts(c),'source':out['source'],'strict_anchor':bool(out['independent']),
        'clock':(raw.get('presentation_clock')or{}).get('state'),'turn_window':(ev.get('local_turn')or{}).get('interval'),
        'gate_state':ev.get('state'),'fills':ledger,'reference':'djokovic_forehand.json / R11','windows':windows}
    for i,row in enumerate(out['items']):
        joints=groups[i]
        # Exact measurement range. Include finite smoothing support for derived signals.
        ranges=[w['support'][i]for w in windows]
        if not ranges:
            a,b=lo,hi
        else:
            a=max(lo,min(x[0]for x in ranges));b=min(hi,max(x[1]for x in ranges))
        rawids=[k for k in range(a,b+1) if all(_observed(fs[k],q) for q in joints)]
        fills=[k for k,x in enumerate(ledger) if a<=x['frame']<=b and x['joint'] in joints]
        pct=len(rawids)/max(b-a+1,1)
        direct=not fills and not row.get('modes')
        row['audit']=dict(support=[a,b],pts_s=[ts(a),ts(b)],joints=joints,raw_runs=compressed(rawids),
             raw_pct=round(100*pct,1),raw_count=len(rawids),span_frames=b-a+1,fill_ids=fills,
             observed_runs_by_joint={str(q):compressed(k for k in range(a,b+1)if _observed(fs[k],q))for q in joints},
             band={q:ref['metrics_band'][row['key']][q]for q in ['lo','hi','p10','p90','n']if q in ref['metrics_band'][row['key']]},
             computed=bool(windows))
        if not row.get('score'):
            row.update(basis='unavailable',confidence='none')
        elif direct:
            row.update(basis='observed',confidence='medium' if out['source']!='motion' else 'low')
        else:
            row.update(basis='estimated',confidence='low')
    return out

