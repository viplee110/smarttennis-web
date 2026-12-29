"""Yellow-green moving components. R6 keeps bright close-up motion candidates."""
import cv2
import numpy as np

def _label(mask):
    # Keep complete pairs of rows, in their original order, to preserve
    # 2x2 block traversal. One blank pair separates any two nonempty bands.
    # No foreground pixel or adjacency is changed.
    rows=None
    h=mask.shape[0]
    if h>=128 and h%2==0:
        active=mask.max(axis=1).reshape(-1,2).any(axis=1)
        active[1:] |= active[:-1].copy()
        if np.count_nonzero(active)<.7*len(active):
            rows=np.flatnonzero(np.repeat(active,2))
            if not rows.size:return None,None,None,None
            mask=mask[rows]
    _,lab,stat,cen=cv2.connectedComponentsWithStatsWithAlgorithm(
        mask,8,cv2.CV_32S,cv2.CCL_GRANA)
    return lab,stat,cen,rows


def _measure_batch(f,prev,hsv,mask,lab,stat,cen,rows,ids,crowded):
    # A single pass over the sparse foreground avoids repeated tiny ROI
    # allocations and median calls. Keep output in the original label order.
    xx,yy=cv2.findNonZero(mask).reshape(-1,2).T
    ly=yy if rows is None else np.searchsorted(rows,yy)
    labels=lab[ly,xx]
    rank=np.full(len(stat),-1,np.int32)
    rank[ids]=np.arange(len(ids))
    rank=rank[labels]
    keep=rank>=0
    xx,yy,rank=xx[keep],yy[keep],rank[keep]
    area=stat[ids,4]
    delta=f[yy,xx].astype(np.int16)-prev[yy,xx]
    motion=np.bincount(rank,weights=np.any(np.abs(delta)>16,axis=1))/area
    # The two middle samples coincide for odd lengths. Use integer pixel
    # values in floating point before adding to avoid uint8 overflow.
    end=np.cumsum(area)
    left=end-1-area//2
    right=end-(area+1)//2
    def median(values):
        order=np.lexsort((values,rank))
        return (values[order[left]].astype(float)+values[order[right]])*.5
    hue,sat,val=map(median,hsv[yy,xx].T)
    gain=median(delta[:,1])
    bw,bh=stat[ids,2:4].T
    large=(area>600)|(bw>60)|(bh>40)
    good=(motion>=.30)&(hue>=29)&(hue<=48)
    good &= ~(large|crowded) | ((val>=155)&(gain>=40)&(motion>=.75)&(sat>=65))
    good &= ~large | (area>=180)
    points=[]
    for j in np.flatnonzero(good):
        i=ids[j]
        cx,cy=cen[i]
        if rows is not None:
            y=int(stat[i,1])
            cy=(round(cy*int(area[j]))+(int(rows[y])-y)*int(area[j]))/int(area[j])
        points.append(dict(x=float(cx),y=float(cy),width=int(bw[j]),height=int(bh[j]),
                           area=int(area[j]),motion=float(motion[j]),fill=float(area[j]/(bw[j]*bh[j])),
                           hue=float(hue[j]),sat=float(sat[j]),brightness=float(val[j]),
                           green_gain=float(gain[j]),large=bool(large[j]),crowded=crowded))
    return points


def detect(f,prev):
    if prev is None: return []
    hsv=cv2.cvtColor(f,cv2.COLOR_BGR2HSV)
    h,w=f.shape[:2]
    m=cv2.inRange(hsv,np.array([27,58,86]),np.array([51,255,255]))
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    found=[]
    def components(mask):
        lab,stat,cen,rows=_label(mask)
        if lab is None:return None,None,None,None,()
        _,_,bw,bh,area=stat.T
        keep=(area>=7)&(area<=w*h*.013)&(bw>=3)&(bh>=3)&(bw<=w*.12)&(bh<=h*.17)
        keep &= (bw>=.18*bh)&(bw<=8*bh)&(area>=.45*bw*bh)
        keep[0]=False
        return lab,stat,cen,rows,np.flatnonzero(keep)
    lab,stat,cen,rows,ids=components(m)
    crowded=len(ids)>48
    if crowded:
        # Re-segment before measuring motion. A ball merged with foliage in
        # the dark-green mask can be arbitrarily far from its blob centroid.
        m=cv2.inRange(hsv,(27,58,155),(51,255,255))
        m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        lab,stat,cen,rows,ids=components(m)
    if len(ids)>=36 and stat[1:,4].sum()<=100000:
        return _measure_batch(f,prev,hsv,m,lab,stat,cen,rows,ids,crowded)
    for i in ids:
        x,y,bw,bh,area=map(int,stat[i])
        fill=area/(bw*bh)
        sel=lab[y:y+bh,x:x+bw]==i
        if rows is not None:
            y=int(rows[y])
        now=f[y:y+bh,x:x+bw][sel]
        then=prev[y:y+bh,x:x+bw][sel]
        delta=now.astype(np.int16)-then
        motion=np.mean(np.any(np.abs(delta)>16,axis=1))
        if motion<.30:continue
        hue,sat,val=np.median(hsv[y:y+bh,x:x+bw][sel],axis=0)
        if hue<29 or hue>48:continue
        gain=float(np.median(delta[:,1]))
        large=area>600 or bw>60 or bh>40
        # Explicitly require a new bright object at the given pixel location.
        if (large or crowded) and not (val>=155 and gain>=40 and motion>=.75 and sat>=65):continue
        if large and area<180:continue
        cx,cy=cen[i]
        if rows is not None:
            # Restore the integer first moment before division to avoid
            # introducing a floating-point offset at the original scale.
            cy=(round(cy*area)+(y-int(stat[i,1]))*area)/area
        found.append(dict(x=float(cx),y=float(cy),width=bw,height=bh,area=area,motion=float(motion),
                          fill=float(fill),hue=float(hue),sat=float(sat),brightness=float(val),green_gain=gain,large=large,crowded=crowded))
    return found


