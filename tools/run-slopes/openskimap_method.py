"""OpenSkiMap's elevation-profile sampling and slope colouring, ported from its TypeScript source:
openskidata-format (extractPointsForElevationProfile, getSlopeGradingScaleForUse, getRunColorName)
and openskimap.org src/components/HeightProfile.tsx (per-step grading, pair merging to <=50 points).
Used for the "OpenSkiMap" panel so it reproduces openskimap.org exactly."""
import math
import numpy as np
R=6371008.8
def hav(a,b):
    la1,lo1,la2,lo2=map(math.radians,(a[1],a[0],b[1],b[0]))
    h=math.sin((la2-la1)/2)**2+math.cos(la1)*math.cos(la2)*math.sin((lo2-lo1)/2)**2
    return 2*R*math.asin(math.sqrt(h))
def profile_points(coords,minres=25):
    seg=[hav(coords[i],coords[i+1]) for i in range(len(coords)-1)]; cum=np.r_[0,np.cumsum(seg)]; L=cum[-1]
    n=math.ceil(L/minres); res=L/n
    pts=[]
    for k in range(n+1):
        s=min(k*res,L); i=min(np.searchsorted(cum,s,side='right')-1,len(seg)-1); f=(s-cum[i])/seg[i] if seg[i] else 0
        pts.append([coords[i][0]+f*(coords[i+1][0]-coords[i][0]), coords[i][1]+f*(coords[i+1][1]-coords[i][1])])
    pts[-1]=list(coords[-1])
    return np.array(pts),res,L
STOPS=[(0.05,None),(0.25,'easy'),(0.4,'intermediate'),(0.8,'advanced'),(1.0,'expert'),(1.2,'freeride'),(math.inf,'extreme')]
RANK={None:0,'novice':1,'easy':2,'intermediate':3,'advanced':4,'expert':5,'freeride':6,'extreme':7}
COLOR={None:'grey','novice':'green','easy':'green','intermediate':'blue','advanced':'black','expert':'black','freeride':'orange','extreme':'orange'}
def classify(x,y):
    out=[]
    for i in range(len(x)):
        d=None
        if i<len(x)-1:
            hd=x[i+1]-x[i]
            if hd>0:
                st=abs((y[i]-y[i+1])/hd); d=next(df for m,df in STOPS if m>st)
        elif out: d=out[-1][2]
        out.append((x[i],y[i],d))
    return out
def smooth(pts,maxp=50):
    while len(pts)>maxp:
        r=[]
        for i in range(0,len(pts)-1,2):
            a,b=pts[i],pts[i+1]; r.append((a[0],a[1],a[2] if RANK[a[2]]>=RANK[b[2]] else b[2]))
        if not r or r[-1] is not pts[-1]: r.append(pts[-1])
        pts=r
    return pts
