"""R8 coarse motion resemblance. Never establishes impact, ball speed or teaching correctness."""
import math
import evidence13 as audit
from statistics import median
import numpy as np
import kinetic_chain as kc
from diagnose import ORDER, TIMING_MIN_LOADING, _acceptable
from score_gate import coverage, window_issues

NAMES=['躯干与手臂的运动先后','X-factor · 肩髋分离幅度','手腕离髋前后距离（绝对值）','手腕相对髋部高度','所选帧前的转体占比']
HINTS={
 'view':'请指定持拍侧面或前方约 45°。其他机位仅在肩髋清晰时估算分离幅度。',
 'hand':'持拍手不一致，请指定左右手重新分析。',
 'time':'时间戳不可靠，无法比较动作时序。',
 'motion':'该处没有足够的前挥运动证据，请核对挥拍片段和所选帧。',
 'confirm':'请对照原片选择触球帧并点确认，才能估计这一项。',
 'conflict':'所选帧与清晰的球轨转向相距较远，请核对选段。',
 'short':'前挥帧数不足，请保留完整引拍并用较高帧率拍摄。',
 'order':'时差小于一帧或先后不确定，无法区分。',
 'crop':'选段太短，请向前保留准备动作，向后保留完整随挥。',
 'trunk':'肩或髋在关键时段不可见，请检查遮挡和取景。',
 'arm':'持拍肘腕或躯干在前挥时段被挡，请确保连续入画。',
 'wrist':'所选帧附近手腕或肩髋不可见，请核对画面。',
 'geometry':'姿态深度或比例不可信，请核对骨架。',
 'spread':'相邻选帧结果变化过大，请重新核对触球帧。',
 'pose':'缺少可信姿态，无法估计。','gap':'缺帧较长或运动不连续，请保留关节清晰的连续画面。'}
CORE=[11,12,23,24]

def grade(value,band):
    # Symmetric style distance, including rotation. No "more is always better".
    lo,hi=_acceptable(band)
    gap=max(0., band['lo']-value,value-band['hi'])
    return max(1,min(5,math.floor(5/(1+gap/(hi-lo))+.5)))

def visible(fs,i,joints):
    if not 0<=i<len(fs) or not fs[i].get('world') or coverage(fs,joints,i,i)!=1:return False
    w=np.asarray(fs[i]['world'],float)[joints,:3]
    return bool(np.isfinite(w).all())

def motion_check(fs,left,right,c,fps,wr):
    # Require a moving wrist relative to the hips, not camera translation.
    # With a masked wrist we can still check the shoulders for trunk-only items.
    r=max(3,round(.10*fps))
    if c-r<left or c+r>right:return False,False
    arm=[];body=[]
    for i in range(c-r,c+r+1):
        if not visible(fs,i,CORE):continue
        im=np.asarray(fs[i]['img'],float)
        hip=im[[23,24],:2].mean(axis=0)
        sh=im[[11,12],:2].mean(axis=0)
        height=hip[1]-sh[1]
        if height<.045:continue
        body.append((i,(im[12,0]-im[11,0])/height))
        if visible(fs,i,[wr]):arm.append((i,(im[wr,0]-hip[0])/height))
    def span(pts,threshold):
        a=[x for i,x in pts if i<=c-r//2];b=[x for i,x in pts if i>=c+r//2]
        return bool(len(a)>=2 and len(b)>=2 and abs(median(a)-median(b))>=threshold)
    return span(arm,.18),span(body,.10)

def estimate(lm,hand,view,c,start,bounds,evidence,gate,reference,*,extra=None):
    raw=lm;old=list(bounds);bounds=list(extra or old)
    ledger=[];windows=[]
    if (view in ('side_hitting_arm','front_oblique_45') and hand in ('R','L') and not gate.get('hand_conflict')
        and 0<=bounds[0]<=start<c<bounds[1]<len(lm['frames']) and lm.get('presentation_clock',{}).get('state')=='uniform'):
        lm,ledger=audit.local_copy(lm,hand,bounds)
    for e in ledger:
        point=lm["frames"][e["frame"]];j=e["joint"]
        e.update(value_world=point["world"][j],value_img=point["img"][j][:3])
    out=_calculate(lm,hand,view,c,start,bounds,evidence,gate,reference,raw,windows,old,ledger)
    out=audit.provenance(out,raw,hand,reference,evidence,old,ledger,windows)
    items=out['items']
    out['total_25']=sum(r['score'] for r in items) if out['count']==5 else None
    out['total_span']=[sum(r['span'][i] for r in items) for i in (0,1)] if out['count']==5 else None
    return out

def _calculate(lm,hand,view,c,start,bounds,evidence,gate,reference,raw,windows,old,ledger):
    rows=[dict(key=k,label=n,score=None,reason=[],hint='') for k,n in zip(ORDER,NAMES)]
    fs=[f if f.get('world') else {**f,'img':None} for f in lm['frames']]
    lm={**lm,'frames':fs}
    fps=float(lm['fps']);left,right=map(int,bounds)
    manual=evidence.get('state')=='user_selected' and evidence.get('selected_frame')==c
    strong=bool(gate.get('contact_supported'))
    # Only a directly observed, well-separated two-flight change can anchor
    # a coarse estimate. This is not a racket contact or a strict grade.
    q=evidence.get('local_turn') or {}
    flight=bool(q.get('method')=='two_flights' and q.get('state')=='turn_preview'
                and q.get('coarse') and q.get('observed_center') and q.get('frame')==c
                and evidence.get('pose_preview')=='local_turn_preview'
                and lm.get('presentation_clock',{}).get('state')=='uniform')
    source='manual' if manual else 'image' if strong else 'flight' if flight else 'motion'
    result=dict(source=source,independent=strong,items=rows,count=0,contact=c,start=start,bounds=[left,right])
    def block(reason,indices=range(5)):
        for i in indices:
            if reason not in rows[i]['reason']:rows[i]['reason'].append(reason)
            if not rows[i]['hint']:rows[i]['hint']=HINTS[reason]
        return result
    # World-axis separation is independent of the selected ball and wrist.
    # Unspecified cameras cannot authorize the other four comparisons.
    oblique=view=='front_oblique_45'
    unknown=view not in ('side_hitting_arm','front_oblique_45')
    result['view']=view
    if unknown:block('view',[0,2,3,4])
    if hand not in ('R','L'):return block('hand')
    if gate.get('hand_conflict'):block('hand',[0,2,3,4])
    if not 0<=left<=start<c<right<len(fs) or not math.isfinite(fps) or fps<=0:return block('crop')
    wr=16 if hand=='R' else 15
    arm,body=motion_check(fs,left,right,c,fps,wr)
    result['cue']=[arm,body]
    if not (arm or body):return block('motion')
    if not arm:block('wrist',[0,2,3])
    if lm.get('presentation_clock',{}).get('state')!='uniform':block('time',[0,4])
    win=evidence.get('window')
    if manual and evidence.get('auto_state')=='supported_candidate' and win and max(win[0]-c,c-win[1])>max(2,round(.1*fps)):
        return block('conflict')
    # Weak auto anchors never unlock wrist-at-contact comparisons. Use the
    # whole +/- 50ms range, not just one pose-only frame, for trunk motion.
    rad=max(2,math.ceil(.05*fps)) if source=='motion' else 1
    if source=='motion':
        block('confirm',[2,3])
    if left>c-rad-2 or right<c+rad+2:return block('crop')
    anchors=set(range(c-rad,c+rad+1))
    if strong and win:anchors.update(range(win[0],win[1]+1))
    if source=='flight':
        anchors.update(q['interval'])
        result['flight_interval']=q['interval']
    if min(anchors)<=start or max(anchors)>=right:return block('crop')
    result['anchors']=sorted(anchors)
    if not visible(fs,c,CORE):return block('trunk')
    if not visible(fs,c,[wr]):block('wrist',[2,3])
    # Work on this shot only. No interpolation, gradient or scale may use
    # data outside the observation bounds, even when editing a manual clip.
    sub={**lm,'frames':fs[left:right+1]}
    if not any(f.get('world') for f in sub['frames']):return block('pose')
    world,_,_=kc.load_world(sub)
    # No unrestricted interpolated or invisible sample may qualify an item.
    # Support and raw coverage are checked per joint group below.
    result['isolated_fills']=sorted(set(x['frame']for x in ledger))
    result['projection']=[]
    result['edge_checks']=[]
    result['lags']=[]
    corrected=False
    ranges={1:[],4:[]}
    def mode(idx,how):
        if how not in rows[idx].setdefault('modes',[]):rows[idx]['modes'].append(how)
    if unknown or oblique:
        for idx in range(5):mode(idx,'camera_estimate')
    if old!=list(bounds):
        for idx in (1,4):mode(idx,'extended')
    # A degenerate world fit must not appear stable just because every
    # perturbed sample shares the same bad depth or collapsed pelvis.
    torso=world[:,CORE]
    ax=torso[:,1]-torso[:,0]; pelvis=torso[:,3]-torso[:,2]
    height=np.linalg.norm(torso[:,:2].mean(1)-torso[:,2:].mean(1),axis=1)
    def norm(v):return np.linalg.norm(v,axis=1)
    good=(height>.15)&(height<1.)&(norm(ax)>.2*height)&(norm(ax)<1.6*height)&(norm(pelvis)>.15*height)&(norm(pelvis)<1.4*height)
    if not good[c-left] or np.ptp(torso[:, :, 2])<1e-5:return block('geometry')
    sig=kc.compute_signals(world,fps,hand)
    series=[[] for _ in ORDER]
    for t in sorted(anchors):
        frames=t-start
        if frames<TIMING_MIN_LOADING:
            # A spatial maximum and a body integral are not frame-order tests.
            # For the coarse branch require actual coverage of the preparation,
            # plus a complete local time series; never pad a short segment.
            for idx in (0,1,4):mode(idx,'short_phase')
        secs=frames/fps
        a=max(left,t-round(min(3.,max(.7,1.4*secs))*fps))
        b=min(right+1,t+round(min(1.5,max(.4,.6*secs))*fps)+1)
        if 'short_phase' in rows[1].get('modes',[]):
            if t-a<max(6,round(audit.LIMITS['coarse_min_pre_s']*fps)):block('short',[1,4])
            if c-start<kc.MIN_LOADING_FRAMES or fps<audit.LIMITS['coarse_min_fps']:
                block('short',[0,4])
        issues=window_issues(lm,start,t,hand,(a,b),(left,right))
        lower,upper=audit.requested(t,start,fps)
        windows.append(dict(t=t,required=[lower,upper],used=[a,b-1],support=[
          [max(a,t-round(.6*fps))-5,min(b-1,t+round(.15*fps))+5],
          [a-2,t+2],[t-2,t+2],[t-2,t+2],[a-5,b+4]]))
        # All eligibility below uses raw support or bounded repairs. Never let
        # load_world's padding / missing-pose fallback authorize a measurement.
        for j,js in enumerate([CORE+[wr-2,wr],CORE,CORE+[wr],CORE+[wr],CORE]):
            il,ih=windows[-1]['support'][j];il=max(il,left);ih=min(ih,right)
            needs=[k for k in range(il,ih+1) if not visible(fs,k,js)]
            if needs:
                if j not in (2,3) or len(needs)>1 or c in needs:block('gap',[j])
                else:mode(j,'sparse')
            if j in (2,3) and (il>t-2 or ih<t+2):block('crop',[j])
            obs=coverage(raw['frames'],js,il,ih)
            if obs<(.8 if j in (2,3) else .9):block('gap',[j])
        for j,il,ih in [(0,t-round(.6*fps),t+round(.15*fps)),(1,a,t),(4,a,b-1)]:
            if not good[max(il-left,0):ih-left+1].all():block('geometry',[j])
        for j in [0,1,4]:
            why=issues.get(ORDER[j])
            if why:
                if (j in (1,4) and why=='incomplete_window' and source!='motion' and fps>=30
                        and lm.get('presentation_clock',{}).get('state')=='uniform'
                        and audit.length_ok(lower,upper if j==4 else t,t,a,b-1,fps,len(fs))):
                    # Check local rolling coverage even when window_issues stops early.
                    if coverage(fs,CORE,a,t if j==1 else b-1)<1:block('trunk',[j])
                    mode(j,'partial')
                else:block('crop' if why=='incomplete_window' else 'arm' if j==0 else 'trunk',[j])
        v=kc._crop_signals(sig,a-left,b-left)
        m=kc.compute_metrics(v,t-a,secs)
        lag=m['prox_lead_s']*fps
        result['lags'].append(round(lag,4))
        if abs(lag)<=1:mode(0,'close_peaks')
        if lower<a or upper>b-1:
            alt=audit.edge_tests(v,t,a,b-1,lower,upper)
            result['edge_checks'].append(dict(t=t,trimmed=alt))
            for j in (1,4):
                if lower<a or (j==4 and upper>b-1):
                    if j in alt:ranges[j].append(alt[j])
                    else:block('crop',[j])
        series[0].append(lag/frames)
        series[1].append(float(m['xfactor_magnitude']))
        # Reject implausible world depth or a collapsed projected torso.
        if series[1][-1]>90:block('geometry',[1])
        if unknown or oblique:
            for k in range(a,t+1):
                if not visible(fs,k,CORE):
                    block('geometry')
                    break
                im=np.asarray(fs[k]['img'])
                checks=[audit.project(world[k-left],im,j) for j in CORE]
                if any(p is None or abs(p[0]-p[1])>audit.LIMITS['max_projection_error'] for p in checks):
                    block('geometry')
                    break
        hs=v['raw']['hip']+v['raw']['shoulder']
        if hs.sum()<1e-6:block('geometry',[0,4])
        series[4].append(float(hs[:t-a].sum()/(hs.sum()+1e-9)))
        if source=='motion':continue
        pairs=[]
        for i in range(t-2,t+3):
            if not left<=i<=right or not visible(fs,i,CORE+[wr]):continue
            w=world[i-left]
            shoulder=(w[11]+w[12])/2;hip=(w[23]+w[24])/2
            scale=np.linalg.norm(shoulder-hip)
            span=np.linalg.norm(w[23]-w[24])
            if not (.15<scale<1.0 and .15*scale<span<1.4*scale):continue
            x,y=kc.contact_point(w,hand)
            im=np.asarray(fs[i]['img'])
            dy=(im[23,1]+im[24,1]-im[11,1]-im[12,1])/2
            if dy<.045:continue
            iy=((im[23,1]+im[24,1])/2-im[wr,1])/dy
            pr=audit.project(w,im,wr)
            if pr is None or abs(pr[1]-pr[0])>audit.LIMITS['max_projection_error'] or x>2 or abs(y)>2:continue
            if abs(iy-y)>.45:corrected=True
            if t==c:result['projection'].append([i,round(pr[0],4),round(pr[1],4),x,y])
            pairs.append((float(x),float(y)))
        if t==c:
            # Independently check the exact frame, not just its neighbours.
            im=np.asarray(fs[c]['img'])
            dy=(im[23,1]+im[24,1]-im[11,1]-im[12,1])/2
            pr=audit.project(world[c-left],im,wr)
            if pr is None or abs(pr[0]-pr[1])>audit.LIMITS['max_projection_error']:
                block('geometry',[2,3])
        if len(pairs)<4:
            block('wrist' if coverage(fs,CORE+[wr],t-2,t+2)<.8 else 'geometry',[2,3]);continue
        for j in [2,3]:series[j].append(median(p[j-2]for p in pairs))
    if min(series[0])<=0<=max(series[0]):mode(0,'close_peaks')
    if corrected:
        # Keep the body-axis metric, but compare only like-for-like projections.
        # Veto an unstable wrist depth/forearm length in the rescued region.
        if c-2<left or c+2>right or not all(visible(fs,k,CORE+[wr,wr-2])for k in range(c-2,c+3)):
            block('geometry',[2,3])
        else:
            pts=world[c-left-2:c-left+3];sz=np.linalg.norm(pts[:,wr,:]-pts[:,wr-2,:],axis=1)
            scale=float(np.median(height[c-left-2:c-left+3]))
            if (min(sz)<.70*max(sz) or min(sz)<.16*scale or max(sz)>1.25*scale
                    or np.max(abs(np.diff(pts[:,wr,2])))>.32*scale):
                block('geometry',[2,3])
            for j in (2,3):mode(j,'axis_check')
    for i,(row,xs)in enumerate(zip(rows,series)):
        row['samples']=[round(float(x),5)for x in xs if math.isfinite(x)]
        if row['reason']:continue
        if len(xs)!=len(anchors)or not all(math.isfinite(x) for x in xs):block('pose',[i]);continue
        band=reference['metrics_band'][row['key']]
        low,high=_acceptable(band)
        grades=[grade(x,band)for x in xs]
        tested=list(xs);row['anchor_grades']=grades
        # A short phase can express overlap, not which link moved first.
        # Include the full ±1-frame sensitivity in the displayed range.
        if i==0 and ('close_peaks' in row.get('modes',[]) or 'short_phase' in row.get('modes',[])):
            # A grade for overlap is possible even if the sign is unresolved.
            # Perturb the *measured lag* by a full frame both ways at each anchor.
            tested.extend(x+d/(t-start)for x,t in zip(xs,sorted(anchors))for d in (-1,1))
            if (fps<audit.LIMITS['coarse_min_fps'] or max(grades)-min(grades)>1 or
                (min(result['lags']) < -1 and max(result['lags']) > 1) or
                any(np.max(sig['raw'][k][max(0,c-left-round(.6*fps)):c-left+1])<.1 for k in ('hip','shoulder','upper_arm','forearm','wrist'))):
                block('order',[i]);continue
        if 'partial'in row.get('modes',[]):
            if not ranges.get(i):block('crop',[i]);continue
            tested+=ranges[i]
        tg=[grade(x,band)for x in tested]
        if max(xs)-min(xs)>.5*(high-low) or max(tg)-min(tg)>1:
            # A fast rising wrist can traverse adjacent bins. Only a directly
            # observed two-flight interval may refine its supported time range.
            # Expose the full ±1 sensitivity, never choose a favourable grade.
            inter=q.get('interval')or[]
            is_height=(i==3 and source=='flight' and len(inter)==2 and inter[1]==inter[0]+1
                and c in inter and not q.get('holes') and not row.get('modes') and fps>=30
                and not any(c-3<=e['frame']<=c+3 for e in ledger)
                and len(xs)==3 and max(xs)-min(xs)<=.5*(high-low)
                and abs(grades[-1]-grades[0])==2 and len(set(grades))==3)
            if is_height:
                v1=np.diff(xs);pj=result['projection']
                is_height=(len(pj)==5 and min(abs(v1))>0 and min(abs(v1))>=.5*max(abs(v1))
                    and np.all(np.diff([p[1]for p in pj])[1:3]*v1>0)
                    and np.all(np.diff([p[2]for p in pj])[1:3]*v1>0))
            if is_height:
                mode(i,'fast_height')
                row['flight_grades']=[grades[sorted(anchors).index(t)]for t in inter]
            else:
                # Separate strict numerical stability from ordinal observability.
                # Keep every tested anchor, including the original uncertainty.
                # Only accept a concentrated, finite band with full raw support.
                lo,hi=windows[0]['support'][i][0],windows[-1]['support'][i][1]
                js=CORE+([wr-2,wr] if i==0 else [wr] if i in (2,3) else [])
                supported=all(visible(raw['frames'],k,js) for k in range(max(left,lo),min(right,hi)+1))
                ordered=all(x<=y for x,y in zip(xs,xs[1:])) or all(x>=y for x,y in zip(xs,xs[1:]))
                spread=max(grades)-min(grades)
                if (not supported or len(xs)<3 or fps<audit.LIMITS['coarse_min_fps']
                    or spread>audit.LIMITS['coarse_anchor_span'] or (spread>1 and not ordered)
                    or max(tg)-min(tg)>=4 or max(xs)-min(xs)>high-low
                    or (i==0 and spread>1)):
                    block('spread',[i]);continue
                mode(i,'sensitive')
        # A non-monotone band may straddle the reference. Include the
        # actual returned median grade even if it is between sampled grades.
        central=grade(median(xs),band)
        tg.append(central)
        row.update(score=central,span=[min(tg),max(tg)],
                   range=[round(min(tested),4),round(max(tested),4)],state='estimate')
        result['count']+=1
    return result
