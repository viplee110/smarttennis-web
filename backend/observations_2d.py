"""Visible image-plane observations; no 3-D inference, interpolation, or scores.

Each metric uses only the joints relevant to its own calculation. 80% coverage
of the stated window is required. Angle values are image projections, not
anatomical joint angles; no fixed 'correct' angle claimed.
"""
import numpy as np
def analyze(data,lo,hi,w,h,hand='R',contact=None):
    frames=data['frames']; hi=min(hi,len(frames)-1);lo=max(0,lo)
    if not (w>0 and h>0 and hi>=lo):return []
    def xy(f,idx):
        a=f.get('img')
        if not a:return None
        p=np.asarray([a[i] for i in idx],float)
        if not (np.all(np.isfinite(p)) and np.all(p[:,3]>=.6) and np.all((p[:,:2]>=0)&(p[:,:2]<=1))):return None
        return p[:,:2]*[w,h]
    sh,el,wr=(12,14,16) if hand=='R' else (11,13,15)
    # Do not estimate a joint angle when one projected segment is tiny.
    def angle(p):
        a,b,c=p; u=a-b;v=c-b;n1=np.linalg.norm(u);n2=np.linalg.norm(v)
        if min(n1,n2)<12:return None
        return float(np.degrees(np.arccos(np.clip(np.dot(u,v)/(n1*n2),-1,1))))
    def stance(p):
        a,b,a1,b1,l,r=p; t=np.linalg.norm((a+b-a1-b1)/2)
        return float(abs(l[0]-r[0])/t) if t>=25 else None
    def wrist_y(p):
        a,b,a1,b1,hand=p;t=np.linalg.norm((a+b-a1-b1)/2)
        return float(((a1[1]+b1[1])/2-hand[1])/t) if t>=25 else None
    specs=[
      ('projected_ankle_spacing','双脚水平间距（画面比例）',[11,12,23,24,27,28],stance,'躯干长度','建议全身入镜，两脚都能看清；摄像机保持固定。'),
      ('projected_left_knee','左膝弯曲（画面内角）',[23,25,27],angle,'°','建议前斜面拍摄，左髋、膝、脚踝不要被身体遮挡。'),
      ('projected_right_knee','右膝弯曲（画面内角）',[24,26,28],angle,'°','建议前斜面拍摄，右髋、膝、脚踝不要被身体遮挡。'),
      ('projected_elbow','持拍侧肘部（画面内角）',[sh,el,wr],angle,'°','建议持拍侧侧面、手肘和手腕连续入画。'),
      ('projected_wrist_height','持拍手腕相对髋部高度（画面比例）',[11,12,23,24,wr],wrist_y,'躯干长度','建议持拍侧侧面，手腕与躯干均可见。')
    ]
    rows=[]
    for key,label,joints,fn,unit,hint in specs:
        def vals(start,end):
            out=[]
            for f in frames[max(lo,start):min(hi,end)+1]:
                p=xy(f,joints)
                if p is None:continue
                v=fn(p)
                if v is not None and np.isfinite(v):out.append(v)
            return np.asarray(out)
        vs=vals(lo,hi);cov=len(vs)/(hi-lo+1)
        avail=cov>=.8 and len(vs)>=5
        row={'key':key,'label':label,'unit':unit,'coverage':round(cov,3),'state':'observed_2d' if avail else 'insufficient_visibility',
             'range_p10_p90':[round(float(np.percentile(vs,10)),2),round(float(np.percentile(vs,90)),2)] if avail else None,
             'median':round(float(np.median(vs)),2) if avail else None,'capture_hint':None if avail else hint,
             'contact_range':None}
        # Independent contact evidence only. Use supported local windows
        # for each of center-1,center,center+1; do not impute unobserved frames.
        if contact is not None and lo<=contact-3 and contact+3<=hi:
            med=[]
            for c in (contact-1,contact,contact+1):
                u=vals(c-2,c+2)
                if len(u)>=4:med.append(float(np.median(u)))
            if len(med)==3:row['contact_range']=[round(min(med),2),round(max(med),2)]
        rows.append(row)
    return rows
