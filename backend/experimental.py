"""Local SmartTennis v1 experimental backend. Does not patch application or frontend."""
import numpy as np
import statistics as stats
import kinetic_chain as kc
import diagnose
from dataclasses import dataclass

@dataclass(frozen=True)
class Config:
    local_radius_s: float = 1.50
    local_fraction: float = .45
    global_floor_fraction: float = .30
    min_separation_s: float = 1.20
    min_relative_motion: float = .18 # projected torso-length units
    min_visibility: float = .60
    min_coverage: float = .80
    evidence_radius_s: float = .28
CONF=Config()

def image_arrays(frames):
    a=np.full((len(frames),33,4),np.nan)
    for i,f in enumerate(frames):
        if f.get("img") is not None:
            a[i]=f["img"]
    return a

def window_quality(img, lo,hi, joints,config=CONF):
    x=img[max(0,lo):min(len(img),hi),joints,:]
    if not len(x): return 0.0
    return float(np.all(np.isfinite(x[:,:,:3]) & (x[:,:,3:4]>=config.min_visibility),axis=(1,2)).mean())

def local_candidates(data, hand='R', config=CONF):
    frames=data['frames']; fps=float(data['fps']); T=len(frames)
    facing=kc.detect_facing(frames)
    wr=kc.R_WR if hand=='R' else kc.L_WR
    elbow=kc.R_EL if hand=='R' else kc.L_EL
    shoulder=kc.R_SH if hand=='R' else kc.L_SH
    img=image_arrays(frames)
    fpos,vf=kc._fwd_track(frames,hand,facing)
    # Body-relative projected arm motion guards against pure translation.
    hip=(kc._img_track(frames,kc.L_HIP)+kc._img_track(frames,kc.R_HIP))/2
    sh=(kc._img_track(frames,kc.L_SH)+kc._img_track(frames,kc.R_SH))/2
    wrist=kc._img_track(frames,wr)
    torso=np.linalg.norm(sh-hip,axis=1)
    rel=(wrist[:,0]-(hip[:,0]+sh[:,0])/2)/np.maximum(torso,1e-5)
    rel=kc._smooth(facing*rel,5)
    max_v=float(np.max(vf)); rad=max(1,round(config.local_radius_s*fps))
    gap=max(1,round(config.min_separation_s*fps)); floor=config.global_floor_fraction*max_v
    rejected=[]; peaks=[]
    for p in range(1,T-1):
        if not (vf[p]>=vf[p-1] and vf[p]>=vf[p+1] and vf[p]>=floor): continue
        threshold=max(floor,config.local_fraction*np.max(vf[max(0,p-rad):min(T,p+rad+1)]))
        if vf[p]<threshold: continue
        e=max(1,round(config.evidence_radius_s*fps))
        lo=max(0,p-e); hi=min(T,p+e+1)
        quality=window_quality(img,lo,hi,[wr,elbow,shoulder,kc.L_HIP,kc.R_HIP],config)
        # Positive torso-relative advance; using a difference, not a position or raw screen speed.
        motion=float(np.max(rel[p:hi])-np.min(rel[lo:p+1]))
        if motion<config.min_relative_motion:
            rejected.append({'peak':p,'quality':quality,'motion':motion,'reason':'body_relative_motion'})
            continue
        record={'peak':p,'quality':quality,'motion':motion,'vf':float(vf[p]),'threshold':float(threshold),'evidence_state':'low_visibility' if quality<config.min_coverage else 'visible_candidate'}
        if peaks and p-peaks[-1]['peak']<gap:
            if vf[p]>peaks[-1]['vf']: peaks[-1]=record
        else: peaks.append(record)
    # Timing and segmentation definition retained from legacy code.
    swings=[]
    for k,s in enumerate(peaks):
        pk=s['peak']; nxt=peaks[k+1]['peak'] if k+1<len(peaks) else T-1
        fwd_hi=min(T-1,nxt,pk+round(.7*fps))
        contact=pk+int(np.argmax(fpos[pk:fwd_hi+1])) if fwd_hi>pk else pk
        lo=max(0,contact-round(2*fps))
        start=lo+int(np.argmin(fpos[lo:contact+1]))
        end=min(T-1,nxt,contact+round(.5*fps))
        swings.append({**s,'swing_start':start,'contact':contact,'end':end})
    return swings,rejected

def legacy(data,ref,hand='R'):
    sw=kc.detect_swing_multiple(data['frames'],float(data['fps']),hand,kc.detect_facing(data['frames']),max_n=1000000)
    out=[]; eligible=[]
    for s in sw:
        z=kc.analyze(data,hand=hand,seg=(s['swing_start'],s['end']))
        rep=diagnose.diagnose(z['metrics'],ref,loading_frames=z['loading_frames'])
        ok=z['metrics_valid'] and abs(z['metrics']['seq_lead'])<=.75
        if ok: eligible.append(z)
        out.append({**s,'analysis_contact':z['contact'],'loading_frames':z['loading_frames'],'metrics':z['metrics'],'report':rep,'aggregate_eligible':ok})
    agg={}
    if eligible:
        m={k:float(stats.median([z['metrics'][k] for z in eligible])) for k in diagnose.ORDER}
        agg=diagnose.diagnose(m,ref,loading_frames=int(stats.median([z['loading_frames'] for z in eligible])),n_swings=len(eligible))
    return {'swings':out,'aggregate':agg}

def evaluate(data,ref,hand='R',config=CONF):
    sw,rejected=local_candidates(data,hand,config); img=image_arrays(data['frames']); fps=float(data['fps'])
    wr=kc.R_WR if hand=='R' else kc.L_WR; el=kc.R_EL if hand=='R' else kc.L_EL; sh=kc.R_SH if hand=='R' else kc.L_SH
    core=[kc.L_HIP,kc.R_HIP,kc.L_SH,kc.R_SH]
    per=[]; metric_pool={k:[] for k in diagnose.ORDER}
    descriptors={'stance_width_torso':[],'swing_duration_s':[],'hip_shift_torso':[]}
    for s in sw:
        z=kc.analyze(data,hand=hand,seg=(s['swing_start'],s['end']))
        rep=diagnose.diagnose(z['metrics'],ref,loading_frames=z['loading_frames'])
        c=z['contact']; lo=s['swing_start']; hi=s['end']+1
        for item in rep['items']:
            k=item['key']
            if k in ('contact_forward','contact_height'):
                q=window_quality(img,c-2,c+3,core+[wr],config)
            elif k=='seq_lead':
                q=window_quality(img,lo,hi,core+[wr,el,sh],config)
            else:
                q=window_quality(img,lo,hi,core,config)
            item['coverage']=round(q,3)
            bad= q<config.min_coverage or not z['metrics_valid'] or (k=='seq_lead' and abs(z['metrics']['seq_lead'])>.75)
            if bad or item.get('locked'):
                item.update(score=None,status='low_confidence',locked=True,ok=None,
                            tip='关键关节可见度或动作时序不足；本项暂不评价。')
            else: metric_pool[k].append(float(z['metrics'][k]))
        vals=[i['score'] for i in rep['items'] if i['score'] is not None]
        rep['score']=round(float(np.mean(vals))) if len(vals)==len(diagnose.ORDER) else None
        rep['scored_dimensions']=len(vals)
        rep['locked']=[i['key'] for i in rep['items'] if i['locked']]
        # Directly measurable proxies only; no normative threshold.
        stance=None; shift=None; duration=None
        w=z['world'][c]
        if window_quality(img,c-2,c+3,core+[27,28],config)>=config.min_coverage:
            h=(w[23]+w[24])/2; shoulder=(w[11]+w[12])/2
            denom=np.linalg.norm(shoulder-h)
            if denom>1e-6:
                stance=float(np.linalg.norm((w[27]-w[28])[[0,2]])/denom)
                descriptors['stance_width_torso'].append(stance)
        if window_quality(img,lo,c+1,core,config)>=config.min_coverage:
            hips=(img[lo:c+1,23,:2]+img[lo:c+1,24,:2])/2
            shoulders=(img[lo:c+1,11,:2]+img[lo:c+1,12,:2])/2
            valid=np.isfinite(hips).all(axis=1)&np.isfinite(shoulders).all(axis=1)
            if np.sum(valid)>=3:
                hv=hips[valid]; scale=np.median(np.linalg.norm(shoulders[valid]-hv,axis=1))
                if scale>1e-6:
                    shift=float(np.max(np.linalg.norm(hv-np.median(hv,axis=0),axis=1))/scale)
                    descriptors['hip_shift_torso'].append(shift)
        if window_quality(img,lo,c+1,core+[wr,el,sh],config)>=config.min_coverage and z['loading_frames']>=10:
            duration=float(z['loading_s']); descriptors['swing_duration_s'].append(duration)
        per.append({**s,'analysis_contact':c,'loading_frames':z['loading_frames'],'metrics':z['metrics'],'report':rep,
                    'descriptors':{'stance_width_torso':stance,'hip_shift_torso':shift,'swing_duration_s':duration}})
    aggregate=[]
    for k,v in metric_pool.items():
        band=ref['metrics_band'][k]; meta=diagnose.METRIC_META[k]
        enough=len(v)>=max(3,int(np.ceil(len(sw)*.5))); median=float(np.median(v)) if v else None
        spread=float(np.percentile(v,75)-np.percentile(v,25)) if len(v)>=3 else None
        score=diagnose._subscore(median,band,meta['direction']) if enough else None
        aggregate.append({'key':k,'label':meta['label'],'median':median,'n':len(v),'total':len(sw),'iqr':spread,'score':score})
    desc={k:{'median':float(np.median(v)) if v else None,'iqr':float(np.percentile(v,75)-np.percentile(v,25)) if len(v)>=3 else None,'n':len(v),'total':len(sw),'score':None} for k,v in descriptors.items()}
    intervals=np.diff([s['analysis_contact']/fps for s in per])
    desc['interval_s']={'median':float(np.median(intervals)) if len(intervals) else None,'iqr':float(np.percentile(intervals,75)-np.percentile(intervals,25)) if len(intervals)>=3 else None,'n':len(intervals),'score':None}
    scores=[x['score'] for x in aggregate if x['score'] is not None]
    return {'swings':per,'rejected':rejected,'aggregate':{'score':round(float(np.mean(scores))) if len(scores)==len(diagnose.ORDER) else None,'items':aggregate,'descriptors':desc},'config':config.__dict__}
