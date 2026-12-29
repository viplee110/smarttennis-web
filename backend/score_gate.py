"""Experimental V1 reference-distance stability wrapper; no production changes."""
import math
from statistics import median
from diagnose import ORDER, METRIC_META, TIMING_LOCKED, TIMING_MIN_LOADING, _acceptable, _status, _subscore

def coverage(frames,joints,lo,hi):
    flags=[]
    for f in frames[max(0,lo):min(len(frames),hi+1)]:
        a=f.get('img')
        flags.append(bool(a and all(len(a[j])>=4 and a[j][3]>=.6 and 0<=a[j][0]<=1 and 0<=a[j][1]<=1 for j in joints)))
    return sum(flags)/len(flags) if flags else 0

def evidence(data,start,contact,hand='R',observation_window=None):
    fs=data['frames']; core=[11,12,23,24]; arm=[12,14,16] if hand=='R' else [11,13,15]
    local=coverage(fs,core+arm,contact-2,contact+2)
    active=coverage(fs,core+arm,start,contact)
    trunk=coverage(fs,core,start,contact)
    post_end=min(len(fs)-1,contact+max(round((contact-start)*.6),round(.4*data['fps'])))
    rotation=coverage(fs,core,start,post_end)
    if observation_window is not None:
        # Exact signal crop used by kinetic_chain (exclusive high index).
        a,b=observation_window
        if contact-2<a or contact+2>=b:local=0.0
        active=coverage(fs,core+arm,max(a,contact-round(.6*data['fps'])),min(b-1,contact+round(.15*data['fps'])))
        trunk=coverage(fs,core,a,min(b-1,contact))
        rotation=coverage(fs,core,a,b-1)
    return dict(seq_lead=active, xfactor_magnitude=trunk, contact_forward=local,contact_height=local,rot_pre_frac=rotation)

def window_issues(data, start, c, hand, window, bounds):
    """A cropped or locally occluded motion is not a fully observed motion."""
    fps=data['fps']; pre=(c-start)/fps
    a,b=window
    first,last=bounds
    trunk=[11,12,23,24]
    arm=trunk+([13,15] if hand=='L' else [14,16])
    left=c-round(min(3.,max(.7,1.4*pre))*fps)
    right=c+round(min(1.5,max(.4,.6*pre))*fps)
    # Use the same 80% rule on rolling five-frame supports. Do not move
    # the measured peak away from a gap or count interpolated poses as evidence.
    issues={}
    for key,lo,hi,joints in (
        ('seq_lead',c-round(.6*fps),c+round(.15*fps),arm),
        ('xfactor_magnitude',left,c,trunk),
        ('rot_pre_frac',left,right,trunk)):
        if lo<a or hi>=b:
            issues[key]='incomplete_window'
            continue
        pad=2 if key=='xfactor_magnitude' else 5
        lo=max(first,lo-pad); hi=min(last,hi+pad)
        if any(coverage(data['frames'],joints,i,i+4)<.8 for i in range(lo,hi-3)):
            issues[key]='local_visibility_gap'
    return issues

def approximate(x): return int(round(x))

def assess(variants, reference, view='side', require_visibility=True, front45_validated=False):
    """Each variant has metrics, loading_frames, coverage optionally. Distinct metric evidence matters.
    'reference_only' deliberately allows historical diagnostics without certifying visibility."""
    rows=[]; band_all=reference['metrics_band']; eligibility=view=='side' or (view=='front45' and front45_validated)
    for k in ORDER:
        band=band_all[k]; direction=METRIC_META[k]['direction']; p10,p90=_acceptable(band)
        x=[]; scores=[]; labels=[]; blockers=set()
        if not eligibility: blockers.add('view_not_validated')
        for v in variants:
            if k in v.get('issues',{}): blockers.add(v['issues'][k])
            val=v['metrics'].get(k)
            if val is None or not math.isfinite(val): blockers.add('missing_metric'); continue
            if k in TIMING_LOCKED and (v.get('loading_frames') is None or v['loading_frames']<TIMING_MIN_LOADING): blockers.add('loading_too_short')
            # seq_lead is normalized to forward-swing duration. A one-frame
            # or smaller lead is not validated as distinguishable in real footage.
            if k=='seq_lead' and v.get('loading_frames') is not None and abs(val)*v['loading_frames']<=1:
                blockers.add('below_one_frame_resolution')
            if require_visibility and v.get('coverage',{}).get(k,0)<.8: blockers.add('visibility_insufficient')
            x.append(val);scores.append(_subscore(val,band,direction))
            status=_status(val,band)
            labels.append('near_reference' if status in ('in_band','acceptable') or direction=='higher' and status=='above' or direction=='lower' and status=='below' else status)
        if len(x)<3: blockers.add('insufficient_perturbations')
        if x:
            normalized=(max(x)-min(x))/max(p90-p10,1e-9)
            if normalized>.5: blockers.add('metric_variability')
            if max(scores)-min(scores)>20: blockers.add('score_variability')
            # A discrete advice threshold may be crossed even if measured values and numeric scores are stable.
            # Keep numerical evidence strict; withhold only categorical direction when its classification varies.
        else: normalized=None
        direction_stable=bool(labels) and len(set(labels))==1
        stable=not blockers and eligibility
        observed = eligibility and not blockers.intersection({'missing_metric','visibility_insufficient','loading_too_short','insufficient_perturbations','local_visibility_gap','incomplete_window','hand_conflict'})
        rows.append({'key':k,'label':{"contact_forward":"持拍手腕·前后距离（绝对值）","contact_height":"持拍手腕·相对高度"}.get(k,METRIC_META[k]['label']),'state':'stable' if stable else 'observation_only',
                     'reason':sorted(blockers),'reference_direction':labels[0] if stable and direction_stable else None,
                     'direction_stable':bool(stable and direction_stable),
                     'advice_note':'参考区间边界附近，暂不给出偏高或偏低建议' if stable and not direction_stable else None,
                     'value_median':round(median(x),3) if x and observed else None,'value_range':[round(min(x),3),round(max(x),3)] if x and observed else None,
                     'normalized_span':round(normalized,3) if normalized is not None else None,
                     'score_reference_median':approximate(median(scores)) if scores and stable else None,
                     'score_sensitivity_range':[round(min(scores)),round(max(scores))] if scores and observed and 'below_one_frame_resolution' not in blockers else None})
    n=sum(r['state']=='stable' for r in rows)
    # fixed denominator, paired same-variant complete scores; no mixed five-vs-three metric results
    totals=[sum(_subscore(v['metrics'][k],band_all[k],METRIC_META[k]['direction']) for k in ORDER)/len(ORDER) for v in variants] if n==len(ORDER) else []
    return {'view':view,'visibility_checked':require_visibility,'stable_count':n,'metric_count':len(ORDER),
            'overall_reference_median':approximate(median(totals)) if totals else None,
            'overall_reference_range':[round(min(totals)),round(max(totals))] if totals else None,
            'reference_label':'与德约正手参考样本的相似度（非技术水平或标准动作）',
            'view_note':'45°尚未开发验证' if view=='front45' and not front45_validated else '其他机位只展示可直接观察的二维特征' if not eligibility else None,
            'metrics':rows}
