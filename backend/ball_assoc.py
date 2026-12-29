"""Frozen raw detector followed by motion-beam association and image ROI recovery.
No video-specific frame labels or geometry; event windows inferred using image-plane direction changes."""
from pathlib import Path
import cv2,numpy as np,json,sys,math
from collections import defaultdict

def path_track(det,maxgap=13):
    nodes=[(int(f),d) for f,ds in det.items() for d in ds]
    nodes.sort(key=lambda x:x[0]);beams=[]
    for i,(f,p) in enumerate(nodes):
        options=[(1.6-.12*f-.004*max(0,p['area']-300),[i],0,None)]
        for j in range(i-1,-1,-1):
            g,q=nodes[j];dt=f-g
            if dt>maxgap:break
            if dt<1:continue
            v=np.array([(p['x']-q['x'])/dt,(p['y']-q['y'])/dt])
            vabs=np.linalg.norm(v)
            if not 2.1<=vabs<=190:continue
            for cost,seq,nrev,prior in beams[j]:
                pen=0.1*(dt-1)+.12*abs(math.log((p['area']+8)/(q['area']+8)))+.0025*max(0,p['area']-350)
                rev=0
                if prior is not None:
                    old=np.linalg.norm(prior)
                    if prior[0]*v[0]<0 and min(abs(prior[0]),abs(v[0]))>4:
                        if nrev>=1:continue
                        rev=1
                        pen+=2.0
                    else:
                        dv=np.linalg.norm(v-prior)
                        # allow bounce at ground but disfavor noisy motion and wrong paths.
                        normal=max(6,old*.38)*math.sqrt(dt)
                        if prior[1]>3 and v[1]<-3 and prior[0]*v[0]>0:normal*=2.0
                        if dv>max(30,normal*2.9):continue
                        pen+=min(4.5,(dv/normal)**1.6)*.70
                options.append((cost+1.6-pen,seq+[i],nrev+rev,v))
        options.sort(key=lambda a:a[0],reverse=True)
        # Keep best distinct velocity bins and turn state.
        used=set();keep=[]
        for r in options:
            v=r[-1];k=(r[2],None if v is None else round(float(v[0])/4),None if v is None else round(float(v[1])/4))
            if k not in used:used.add(k);keep.append(r)
            if len(keep)>=28:break
        beams.append(keep)
    if not beams:return {}
    allbeam=[(r[0]-.12*(nodes[-1][0]-nodes[r[1][-1]][0]),r) for bb in beams for r in bb]
    best=max(allbeam,key=lambda a:a[0])[1]
    return {nodes[i][0]:dict(nodes[i][1],source='auto_frozen_color_motion') for i in best[1]}

def infer_events(pts):
    fs=np.array(sorted(pts));xy=np.array([[pts[int(i)]['x'],pts[int(i)]['y']] for i in fs])
    if len(fs)<9:return None,None
    # Four velocities on each side share the central observation. Include the last legal split.
    vx=np.diff(xy[:,0])/np.diff(fs);opts=[]
    for j in range(4,len(vx)-3):
        l=vx[max(0,j-4):j];r=vx[j:j+4]
        a,b=np.median(l),np.median(r)
        if a*b<0 and min(abs(a),abs(b))>5:
            purity=np.mean(np.sign(l)==np.sign(a))+np.mean(np.sign(r)==np.sign(b))
            if purity>=1.75:opts.append((purity+abs(a-b)/100,j))
    if not opts:return None,None
    j=max(opts,key=lambda x:x[0])[1]
    # Turn extremum in local points, may include mixed incoming/outgoing connecting edge.
    ini=np.sign(np.median(vx[j-4:j]))
    lo=max(0,j-4);hi=min(len(fs),j+5)
    h=int(lo+np.argmax(ini*xy[lo:hi,0]));contact=int(fs[h])
    # Last large incoming vertical extremum as bounce; require incoming down then up.
    pre=np.where(fs<contact-4)[0];bounce=None
    if len(pre)>8:
        candidates=[]
        for n in pre[3:-3]:
            dy1=np.median(np.diff(xy[n-3:n+1,1])/np.diff(fs[n-3:n+1]))
            dy2=np.median(np.diff(xy[n:n+4,1])/np.diff(fs[n:n+4]))
            if dy1>2 and dy2<-2:candidates.append(n)
        if candidates:bounce=int(fs[max(candidates,key=lambda k:xy[k,1])])
    return bounce,contact

def pred_xy(i,pts,bounce,contact):
    # Use event-derived partition to avoid fitting across physical discontinuity.
    if contact is not None and i>=contact+1:pool=[j for j in pts if j>=contact+1]
    elif bounce is not None and i>=bounce+1:pool=[j for j in pts if bounce<j and (contact is None or j<=contact)]
    else:pool=[j for j in pts if (bounce is None or j<=bounce) and (contact is None or j<=contact)]
    if len(pool)<3:return None
    near=sorted(pool,key=lambda j:abs(i-j))[:min(7,len(pool))]
    if min(abs(i-j) for j in near)>14:return None
    t=np.array(near)-i;xy=np.array([[pts[j]['x'],pts[j]['y']] for j in near])
    return [float(np.polyval(np.polyfit(t,xy[:,k],2),0)) for k in range(2)]

def roi_detect(frames,i,pred,relax=False):
    f=frames[i];h,w=f.shape[:2];xx,yy=pred;x,y=round(xx),round(yy)
    if not (-20<=x<w+20 and -20<=y<h+20):return None
    x1=max(x-35,0);x2=min(x+35,w);y1=max(y-30,0);y2=min(y+30,h)
    if x2<=x1 or y2<=y1:return None
    roi=f[y1:y2,x1:x2];ha=cv2.cvtColor(roi,cv2.COLOR_BGR2HSV)
    nbs=np.stack([frames[j][y1:y2,x1:x2] for j in range(max(0,i-3),min(len(frames),i+4)) if abs(i-j)>=2],axis=0)
    bg=np.median(nbs,axis=0).astype(np.uint8);dif=np.max(cv2.absdiff(bg,roi),axis=2)
    Y=cv2.inRange(ha,np.array([15,12,75]),np.array([65,255,255]))
    mask=((dif>16) if relax else ((Y>0)&(dif>16))).astype(np.uint8)*255
    if not relax:mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,lab,stat,cen=cv2.connectedComponentsWithStats(mask,8)
    cand=[]
    for k,(a,b,bw,bh,area) in enumerate(stat[1:],1):
        if not(6<=area<=600 and 3<=bw<=45 and 3<=bh<=28 and .3<=bw/bh<=8):continue
        cx,cy=cen[k]+[x1,y1];dist=np.hypot(cx-xx,cy-yy)
        if dist>18:continue
        m=lab[b:b+bh,a:a+bw]==k;medh=np.median(ha[b:b+bh,a:a+bw,0][m]);meds=np.median(ha[b:b+bh,a:a+bw,1][m])
        score=dist-.6*np.sqrt(area)
        if not relax:score+=abs(medh-32)*.3+max(0,35-meds)*.1
        cand.append((score,dict(x=float(cx),y=float(cy),width=int(bw),height=int(bh),area=int(area),source='roi_temporal_difference_only' if relax else 'roi_temporal_difference_relaxed_hsv',pred=pred,search_error_px=float(dist))))
    if cand:return min(cand,key=lambda a:a[0])[1]
    return None

