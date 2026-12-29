"""Short camera-plane flight association. Estimate times only. Never fill a ball position."""
from math import hypot, floor
import time
import numpy as np
import cv2
import local_turn as lt

def scan(sess,shot):
    """Read original frames. Keep candidates separate from selected observations."""
    lm=sess['landmarks']; fps=lm['fps']; c=int(shot['contact']); fs=lm['frames']
    r=int(round(.15*fps))
    lo=max(0,int(shot['swing_start']),c-r)
    hi=min(len(fs)-1,int(shot['end']),c+r)
    d=dict(c=c,lo=lo,hi=hi,fps=fps,frames=[])
    cuts=(sess.get('ball_scan')or [None]*4)[3]or[]
    if hi-lo<7 or any(lo<i<=hi for i in cuts):return d
    cap=cv2.VideoCapture(str(sess['video']))
    try:
        w,h=int(cap.get(3)),int(cap.get(4))
        pos=[lt.joint_pose(f,w,h,sess['real_hand'])for f in fs[lo:hi+1]]
        v=np.array([p for p in pos if p is not None])
        if len(v)<.7*len(pos):return d
        t=float(np.median(v[:,-1]));x,y=np.median(v[:,:2],axis=0)
        # Expand towards the leaving ball only. Estimate facing from actual forward swing.
        dx=np.median(v[-3:,0]-v[-3:,2])-np.median(v[:3,0]-v[:3,2])
        if abs(dx)<.15*t:return d
        sign=1 if dx>0 else -1
        x0,x1=max(0,int(x-(2.25 if sign>0 else 6.4)*t)),min(w,int(x+(6.4 if sign>0 else 2.25)*t))
        y0,y1=max(0,int(y-2.25*t)),min(h,int(y+2.25*t))
        d.update(t=round(t,2),roi=[x0,y0,x1,y1],sign=sign)
        if lo and not cap.set(1,lo):return d
        ims=[]
        for i in range(lo,hi+1):
            ok,im=cap.read()
            if not ok or abs(cap.get(1)-i-1)>.5:return d
            ims.append(im[y0:y1,x0:x1].copy())
        # Real adjacent frames only, never populate a missing timestamp.
        for k in range(1,len(ims)-1):
            pts=lt.feature(ims[k],ims[k-1],ims[k+1],x0,y0,t)
            d['frames'].append(dict(i=lo+k,pose=pos[k],points=pts))
    finally:cap.release()
    return d

def _legs(frames,k,step,sign,scale):
    """Grow backwards from the final incoming point or forwards from the first outgoing point."""
    pts=lambda i:frames.get(i,{}).get('points',[])
    def usable(p):
        # Require two-dimensional support. Keep horizontal motion streaks.
        return min(p[2:4])>=max(3.,.04*scale) and max(p[2:4])<=.60*scale and p[3]<=.29*scale and p[3]<2*p[2]
    pool={}
    for p in pts(k):
        if not usable(p):continue
        for m in (1,2):
            for q in pts(k+m*step):
                if not usable(q):continue
                vx,vy=(q[0]-p[0])/m,(q[1]-p[1])/m
                if not .058*scale<sign*vx<2*scale or abs(vy)>abs(vx)*1.3:continue
                line={0:p,m:q}
                for j in range(m+1,7):
                    if j-max(line)>2:break
                    err,z=min(((hypot(v[0]-p[0]-vx*j,v[1]-p[1]-vy*j),v)for v in pts(k+j*step)if usable(v)),key=lambda a:a[0],default=(1e6,None))
                    if err<.145*scale:line[j]=z
                if len(line)<3 or not any(u[7] for u in line.values()):continue
                key=tuple((k+i*step,*v[:2])for i,v in line.items())
                if key in pool:continue
                z=np.array([u[:2] for u in line.values()])
                t=np.array(list(line),float)*step
                t0=t-t.mean()
                velocity=t0@z/(t0@t0);origin=z.mean(0)-t.mean()*velocity
                rms=float(np.sqrt(np.mean(np.sum((z-origin-np.outer(t,velocity))**2,axis=1))))
                if rms>.065*scale:continue
                sizes=[u[3]for u in line.values()]
                if max(sizes)>2.6*min(sizes):continue
                # An object's own motion relative to the moving wrist. A grip stays with it.
                rel=[]
                for i,x,y in key:
                    wrist=frames[i]['pose']
                    if wrist:rel.append(((i-k)*step,sign*(x-wrist[0]),hypot(x-wrist[0],y-wrist[1])))
                if len(rel)<3 or rel[-1][0]==rel[0][0]:continue
                delta=(rel[-1][1]-rel[0][1])/scale
                rate=delta/(rel[-1][0]-rel[0][0])
                if rate<.105 or delta<.54 or rel[-1][2]-rel[0][2]<.25*scale:continue
                pool[key]=dict(k=k,origin=origin,v=velocity,rms=rms,travel=delta,rate=rate,
                             primary=sum(int(u[7])for u in line.values()),size=float(np.median(sizes)),obs=list(key))
    return list(pool.values())

def solve(d):
    if not d['frames']:return dict(state='abstain',reason='no_usable_area')
    c=d['c']; scale=d['t']; sign=d['sign']
    frames={f['i']:f for f in d['frames']}
    pre={};post={};plans=[];pairs=0
    for k in range(d['lo']+3,d['hi']-3):
        if k not in pre:pre[k]=_legs(frames,k,-1,sign,scale)
        for j in [k+1,k+2]:
            if j>d['hi']-3:continue
            if j not in post:post[j]=_legs(frames,j,1,sign,scale)
            for a in pre[k]:
                for b in post[j]:
                    pairs+=1
                    if a['primary']<2 or not .44<b['size']/a['size']<2.2:continue
                    v=a['v'];u=b['v'];sa=float(np.linalg.norm(v));sb=float(np.linalg.norm(u))
                    turn=1-float(u@v)/(sa*sb)
                    if turn<1.30 or not .65<sb/sa<11:continue
                    # Time of minimum separation of the two independently fitted
                    # flight segments. The crossing coordinate is never a detection.
                    rel=a['origin']-b['origin']+(j-k)*u
                    dt=-float(rel@(v-u))/float((v-u)@(v-u))
                    tau=k+dt
                    if not k-.33<=tau<=j+.33:continue
                    gap=float(np.linalg.norm(rel+dt*(v-u)))/scale
                    if gap>.17:continue
                    h=int(floor(tau+.5))
                    center=frames.get(h,{}).get('pose')
                    if not center:continue
                    px=a['origin']+dt*v
                    near=hypot(px[0]-center[0],px[1]-center[1])/scale
                    if near>1.18:continue
                    aa=a['obs'];bb=b['obs']
                    # A visible event cannot be supported by translating the whole scene.
                    before=[p['pose'][0]-p['pose'][2] for i,p in frames.items()if h-5<=i<h-1 and p['pose']]
                    after=[p['pose'][0]-p['pose'][2] for i,p in frames.items()if h<i<=h+4 and p['pose']]
                    if min(len(before),len(after))<2 or sign*(np.median(after)-np.median(before))<.12*scale:continue
                    observed=next((p for p in aa+bb if p[0]==h),None)
                    holes=[i for track in [aa,bb]for p,q in zip(track,track[1:])if abs(p[0]-q[0])==2 for i in [(p[0]+q[0])//2]]
                    # A missing contact is a time interval only. Even inside one
                    # leg, do not draw or use a virtual ball to pass a gate.
                    loss=4*gap+(a['rms']+b['rms'])/scale+.07*len(holes)+.17*(j-k-1)+.018*abs(tau-c)-.055*(len(aa)+len(bb))-.022*(a['primary']+b['primary'])
                    direct=bool(observed and len(aa)>=4 and len(bb)>=3 and a['primary']>=3
                            and b['primary']>=2 and b['rate']>.22 and gap<=.10 and j==k+1
                            and len(holes)<=1 and max(a['rms'],b['rms'])<=.045*scale)
                    plans.append(dict(frame=h,time_frame=round(tau,3),interval=[k,j],state='turn_preview',
                        point=observed[1:] if observed else None,observed_center=bool(observed),coarse=direct,
                        pre=[p for p in aa if p[0]!=h],post=[p for p in bb if p[0]!=h],
                        near_torso=round(near,3),gap=round(gap,3),loss=round(loss,5),holes=holes,
                        incoming_px=round(sa,2),outgoing_px=round(sb,2),relative=[round(a['rate'],3),round(b['rate'],3)],
                        primary=[a['primary'],b['primary']],support=[len(aa),len(bb)],turn=round(turn,3)))
    if not plans:return dict(state='abstain',reason='no_consistent_change'if pairs else'no_separating_paths')
    plans.sort(key=lambda p:p['loss'])
    win=plans[0]
    for q in plans[1:]:
        if q['loss']-win['loss']>.22:break
        if abs(q['time_frame']-win['time_frame'])>1.15:return dict(state='abstain',reason='timing_conflict')
        # Reject competing identities even at an identical event time.
        other={p[0]:p[1:]for p in q['post']}
        if any(i in other and hypot(x-other[i][0],y-other[i][1])>.28*scale for i,x,y in win['post']):
            return dict(state='abstain',reason='identity_conflict')
    win.update(alternatives=len(plans)-1)
    return win

def review(sess,shot):
    lm=sess['landmarks'];c=shot['contact']
    if sess.get('hand_conflict') or sess.get('view')!='side_hitting_arm' or not 24<=lm.get('fps',0)<=120 or lm.get('presentation_clock',{}).get('state')!='uniform':
        return dict(state='abstain',reason='ineligible',original=c)
    start=time.monotonic()
    try:
        d=scan(sess,shot)
        win=solve(d)
        win.update(original=c,bounds=[d['lo'],d['hi']],roi=d.get('roi'),method='two_flights')
        if win['state']=='turn_preview':
            if win['observed_center']:
                try:rim=lt.compare_rim(sess,win,d['lo'],d['hi'])
                except (ValueError,cv2.error,IndexError,TypeError,RuntimeError,OSError):rim=dict(status='rim_unavailable')
            else:rim=dict(status='unobserved_center')
            win.update(rim=rim)
            if rim['status']=='inconsistent_rim':win.update(state='abstain',coarse=False,reason='contradictory_rim')
    except (ValueError,cv2.error,IndexError,TypeError,RuntimeError,OSError,ArithmeticError):
        win=dict(state='abstain',reason='unreadable',original=c)
    win['elapsed_ms']=round((time.monotonic()-start)*1000)
    return win

