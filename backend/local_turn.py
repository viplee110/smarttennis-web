"""Second-pass ball-turn proposals, bounded to real frames. No generated ball position."""
import cv2
import numpy as np
from math import hypot

def joint_pose(f,w,h,hand):
    p=f.get("img")
    if not p:return None
    ids=[11,12,23,24,16 if hand=='R' else 15]
    a=np.asarray(p,float)[ids]
    if not np.isfinite(a).all() or min(a[:,3])<.60 or (a[:,:2]<0).any() or (a[:,:2]>1).any():return None
    v=a[:,:2]*[w,h]
    hip=v[2:4].mean(axis=0)
    t=float(np.linalg.norm(v[:2].mean(axis=0)-hip))
    if t<30:return None
    return tuple(float(v)for v in [*v[-1],*hip,t])

def feature(im,prev,nxt,ox,oy,t):
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    color=cv2.inRange(hsv,(21,49,75),(54,255,255))
    # Require a transient change in the local patch on both sides of the frame.
    delta=np.minimum(cv2.absdiff(im,prev).max(axis=2),cv2.absdiff(im,nxt).max(axis=2))
    fg=cv2.bitwise_and(color,cv2.inRange(delta,16,255))
    # Motion blur can wash the absolute hue out of a fast exit. Also
    # measure a yellow-green *change* against both observed neighbours.
    b,g,r=cv2.split(im.astype(np.int16)-cv2.addWeighted(prev,.5,nxt,.5,0))
    db,dg,dr=cv2.split(im.astype(np.int16))
    transient=(g>=19)&(r>=9)&(g-b>=10)&(r-b>=1)&(dg>db)&(dg>=dr-18)&(dg>=68)
    fg[transient]=255
    fg=cv2.morphologyEx(fg,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    num,lab,stat,cen=cv2.connectedComponentsWithStats(fg)
    points=[]
    for k in range(1,num):
        x,y,w,h,n=map(int,stat[k])
        if not max(5,.00055*t*t)<=n<=.085*t*t or min(w,h)<2 or max(w,h)>.67*t or w*h>4*n:continue
        if h>2.8*w or w>10*h:continue
        mask=lab[y:y+h,x:x+w]==k
        hue,sat,val=np.median(hsv[y:y+h,x:x+w][mask],axis=0)
        primary=bool(22<=hue<=52 and sat>=49 and val>=75)
        if not primary and (not 15<=hue<=72 or sat<14 or n<.002*t*t):continue
        gain=float(np.mean(delta[y:y+h,x:x+w][mask]))
        strength=(gain+10)*sat*val/(1+abs(hue-34)*.08)
        points.append([round(float(cen[k][0]+ox),1),round(float(cen[k][1]+oy),1),w,h,n,round(float(hue)),round(gain),primary,round(float(strength))])
    return sorted(points,key=lambda p:-p[-1])[:10]

def extract(path,lm,hand,c,bounds,cuts=()):
    fps=lm['fps'];fs=lm['frames']
    r=int(round(.15*fps))
    left=max(c-r,bounds[0],0);right=min(c+r,bounds[1],len(fs)-1)
    out=dict(c=c,fps=fps,lo=left,hi=right,frames=[])
    if right-left<6 or any(left<b<=right for b in cuts):return out
    cap=cv2.VideoCapture(str(path))
    try:
        w,h=int(cap.get(3)),int(cap.get(4))
        pos=[joint_pose(f,w,h,hand)for f in fs[left:right+1]]
        visible=[p for p in pos if p is not None]
        if len(visible)<.7*len(pos):return out
        a=np.asarray(visible);t=float(np.median(a[:,-1]))
        x,y=a[:,:2].mean(0)
        x0,y0=max(0,int(x-3.6*t)),max(0,int(y-2.25*t))
        x1,y1=min(w,int(x+3.6*t)),min(h,int(y+2.25*t))
        if x1<=x0 or y1<=y0:return out
        out.update(t=round(t,2),roi=[x0,y0,x1,y1])
        if left and not cap.set(1,left):return out
        ims=[]
        for i in range(left,right+1):
            ok,im=cap.read()
            if not ok or abs(cap.get(1)-i-1)>.5:return out
            ims.append(im[y0:y1,x0:x1].copy())
        for j,im in enumerate(ims):
            prev=ims[j-1]if j else ims[1];nxt=ims[j+1]if j+1<len(ims)else ims[-2]
            points=feature(im,prev,nxt,x0,y0,t)
            out['frames'].append(dict(i=j+left,pose=pos[j],points=points))
    finally:cap.release()
    return out

def fits(by_i,c,step,t):
    # Link hypotheses across actual moving components only. At most one
    # missing frame between real supports. No point is added to a gap.
    samples=[(abs(i-c),p) for i in range(c+step,c+7*step,step)
             for p in by_i.get(i,[]) if min(p[2:4])>=max(3,.037*t)]
    out={}
    for i,p in samples:
        if i>2:continue
        for j,q in samples:
            if not 1<=j-i<=2:continue
            dx,dy=(q[0]-p[0])/(j-i),(q[1]-p[1])/(j-i)
            if abs(dx)<.065*t or abs(dx)>1.7*t or abs(dy)>1.25*abs(dx):continue
            line={i:p,j:q};err={}
            for k,u in samples:
                if k<=j:continue
                dist=hypot(u[0]-p[0]-dx*(k-i),u[1]-p[1]-dy*(k-i))
                if dist<min(err.get(k,1e6),.13*t) and k-max(line)<=2:
                    line[k]=u;err[k]=dist
            if len(line)<3 or not any(z[7]for z in line.values()):continue
            xx=np.array(list(line),float);pts=np.array(list(line.values()),float)
            X=np.c_[np.ones(len(xx)),xx*step]
            coef=np.linalg.lstsq(X,pts[:,:2],rcond=None)[0]
            residual=np.sqrt(np.mean(((X@coef-pts[:,:2])**2).sum(axis=1)))
            if residual>min(8.,.075*t) or abs(coef[1,0])<.065*t:continue
            out[tuple((k,v[0],v[1])for k,v in line.items())]=(coef,float(residual),line)
    return list(out.values())

def choose(d):
    rows=d['frames'];old=d['c']
    if not rows:return dict(state='abstain',reason='no_window')
    t=d['t'];by_i={f['i']:f['points']for f in rows}
    pose={f['i']:f['pose']for f in rows if f['pose']}
    hits=[];ns=0
    for c in range(d['lo']+3,d['hi']-2):
        if c not in pose or not by_i[c]:continue
        wrist=pose[c][:2]
        before=[p[0]-p[2]for i,p in pose.items()if c-5<=i<=c-2]
        after=[p[0]-p[2]for i,p in pose.items()if c+1<=i<=c+4]
        if min(len(before),len(after))<2:continue
        reach=np.median(after)-np.median(before)
        prior=fits(by_i,c,-1,t);later=fits(by_i,c,1,t)
        if not(prior and later):continue
        ns+=1
        for (a,b),ep,pre in prior:
            if b[0]*reach>=0 or abs(reach)<.12*t:continue
            for (x,y),eo,post in later:
                if y[0]*b[0]>=0:continue
                u,v=np.linalg.norm(b),np.linalg.norm(y)
                turn=1-np.dot(b,y)/(u*v)
                if turn<1.3 or not .55<v/u<10:continue
                # Use line intersection time only as a consistency test on
                # the observed turning frame. Never output a predicted centre.
                dt=np.dot(x-a,b-y)/np.dot(b-y,b-y)
                gap=np.linalg.norm(x-a+(y-b)*dt)/t
                if abs(dt)>.82 or gap>.22:continue
                for p in by_i[c]:
                    near=hypot(wrist[0]-p[0],wrist[1]-p[1])/t
                    if not p[7] or near>1.2 or min(p[2:4])<.035*t:continue
                    residual=min(np.linalg.norm(p[:2]-a),np.linalg.norm(p[:2]-x))/t
                    if residual>.18:continue
                    # Yellow grips rarely approach and leave rapidly on
                    # both sides of the wrist with opposite image velocities.
                    if not any(hypot(z[0]-wrist[0],z[1]-wrist[1])>.52*t for z in pre.values()):continue
                    if not any(hypot(z[0]-wrist[0],z[1]-wrist[1])>.62*t for z in post.values()):continue
                    loss=abs(dt)+3*gap+3*residual+(ep+eo)/t+.02*abs(c-old)-.045*(len(pre)+len(post))
                    pxy=lambda g,s:[[c+s*k,*f[:2]]for k,f in g.items()]
                    hits.append(dict(frame=c,point=p[:2],pre=pxy(pre,-1),post=pxy(post,1),
                            pre_px=round(float(u),2),post_px=round(float(v),2),turn=round(float(turn),2),
                            wrist_torso=round(float(near),3),cross_delta=round(float(dt),3),
                            consistency=round(float(gap),3),loss=round(float(loss),3)))
    if not hits:return dict(state='abstain',reason='inconsistent'if ns else 'short_tracks')
    hits.sort(key=lambda x:x['loss']);win=hits[0]
    if any(abs(q['frame']-win['frame'])>1 and q['loss']-win['loss']<.32 for q in hits[1:]):
        return dict(state='abstain',reason='ambiguous_turn')
    return dict(state='turn_preview',**win)

def compare_rim(sess,hit,lo,hi):
    """Optional on-frame image hoop check. Lack of a rim never certifies contact."""
    import racket_optional
    t=hit['frame']
    if hi-lo<4:return dict(status='insufficient_window')
    a=min(max(lo,t-2),hi-4)
    result=racket_optional.search(sess,dict(swing_start=a,end=a+4),stride=1,focus=t)
    pts=result.get('points',[])
    diag=dict(status='no_same_frame_rim',observed=[p['frame'] for p in pts])
    for p in pts:
        if p['frame']!=t:continue
        r=max(p['axes']);distance=hypot(p['x']-hit['point'][0],p['y']-hit['point'][1])
        diag.update(status='inconsistent_rim' if distance>r*1.65 else 'near_rim',
                    radius=round(float(r),2),distance_px=round(float(distance),2))
    return diag

def review(sess,shot):
    """Only the selected shot. Missing or contradictory evidence keeps the original preview."""
    import time
    c=int(shot['contact']);lm=sess['landmarks']
    if (sess.get('hand_conflict') or sess.get('view')!='side_hitting_arm' or
        lm.get('presentation_clock',{}).get('state')!='uniform' or not 24<=lm.get('fps',0)<=120):
        return dict(state='abstain',reason='eligibility',original=c)
    start=time.monotonic()
    try:
        scan=sess.get('ball_scan')
        d=extract(sess['video'],lm,sess['real_hand'],c,(shot['swing_start'],shot['end']),scan[3]if scan else ())
        answer=choose(d)
        answer.update(original=c,bounds=[int(d['lo']),int(d['hi'])],roi=d.get('roi'))
        if answer['state']=='turn_preview':
            try: rim=compare_rim(sess,answer,d['lo'],d['hi'])
            except (cv2.error,ValueError,RuntimeError,IndexError,TypeError,OSError):rim=dict(status='rim_unavailable')
            answer.update(rim=rim)
            if rim['status']=='inconsistent_rim':
                answer.update(state='abstain',reason='contradictory_rim')
        answer['elapsed_ms']=round((time.monotonic()-start)*1000)
        return answer
    except (cv2.error,ValueError,RuntimeError,IndexError,TypeError,OSError,ArithmeticError):
        return dict(state='abstain',reason='unreadable',original=c)

