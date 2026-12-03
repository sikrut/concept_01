"""Rebuild one OpenSkiMap run on USGS 3DEP 1 m lidar.

usage: python3 build_run.py <workdir> <openskimap_id> <slug> <label> <outdir>

<workdir>/osk/<openskimap_id>.geojson must hold the run as served by
https://api.openskimap.org/features/openskimap/<openskimap_id>.geojson
The lidar window is read from the USGS 1 m tiles (CO_Central_Western_2016) and cached in <workdir>.
Writes <outdir>/<slug>.json (chart data) and <outdir>/<slug>.webp (hillshade).
See README.md for the method and the colour scale."""
import json, math, ast, sys, os, numpy as np, rasterio, shapely
from rasterio.merge import merge
from pyproj import Transformer
from scipy.ndimage import map_coordinates, gaussian_filter
from PIL import Image
work, oid, slug, label, outdir = sys.argv[1:6]
outdir=os.path.abspath(outdir)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from openskimap_method import hav, profile_points, classify, smooth, STOPS, COLOR  # OpenSkiMap's own method (ported)
os.chdir(work)
t=Transformer.from_crs(4326,26913,always_xy=True)
f=json.load(open(f'osk/{oid}.geojson')); props=f['properties']
coords=[c[:2] for c in f['geometry']['coordinates']]
ep=props['elevationProfile']; ep=ast.literal_eval(ep) if isinstance(ep,str) else ep
xy=np.array(t.transform(*np.array(coords).T)).T; ln=shapely.LineString(xy)
# ---- lidar window (2016 USGS 1 m tiles), cached per run
span=xy.max(0)-xy.min(0); pad=max(170, 0.2*span.max())
bounds=(math.floor(xy[:,0].min()-pad-20), math.floor(xy[:,1].min()-pad-20), math.ceil(xy[:,0].max()+pad+20), math.ceil(xy[:,1].max()+pad+20))
cache=f'dem_{slug}.tif'
if not os.path.exists(cache):
    base='/vsicurl/https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1m/Projects/CO_Central_Western_2016/TIFF/'
    tiles=set()
    for x in (bounds[0],bounds[2]):
        for y in (bounds[1],bounds[3]): tiles.add((int(x//10000), int(y//10000)+1))
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR'):
        srcs=[rasterio.open(base+f'USGS_one_meter_x{tx}y{ty}_CO_Central_Western_2016.tif') for tx,ty in sorted(tiles)]
        arr,tr=merge(srcs,bounds=bounds,res=1.0,nodata=-9999)
        prof=srcs[0].profile; prof.update(width=arr.shape[2],height=arr.shape[1],transform=tr,nodata=-9999,compress='deflate',tiled=True,blockxsize=256,blockysize=256)
        with rasterio.open(cache,'w',**prof) as o: o.write(arr)
L=rasterio.open(cache); A=L.read(1).astype(float); T=L.transform
assert (A>-1000).all(), 'lidar gap in window'
def samp(Z,x,y):
    c,r=~T*(x,y); return map_coordinates(Z,[np.asarray(r)-0.5,np.asarray(c)-0.5],order=1)
deg=lambda g:math.degrees(math.atan(g/100))
# Updated grading scale (our rule): OpenSkiMap's North American downhill scale, plus Red for any grade of 75% or more.
UPDATED_SCALE=[(5,'grey'),(25,'green'),(40,'blue'),(75,'black'),(math.inf,'red')]   # upper bound in % grade -> colour
def gcls(g): return next(c for m,c in UPDATED_SCALE if g<m)
def share(x,seg):
    s={}
    for i,c in enumerate(seg): s[c]=s.get(c,0)+x[i+1]-x[i]
    return {k:round(v) for k,v in s.items()}
# ---- OpenSkiMap exactly: stored heights, ~25 m steps, pair-merged classes
pts,res,Lh=profile_points(coords,ep['targetResolution']); assert len(pts)==len(ep['heights'])
ox=np.r_[0,np.cumsum([hav(pts[i],pts[i+1]) for i in range(len(pts)-1)])]; oy=np.array(ep['heights'],float)
raw=classify(ox,oy); sm=smooth(raw); cx=[a for a,b,d in sm]; cl=[COLOR[d] for a,b,d in sm]
def osm_cls(d):
    k=max([j for j in range(len(cx)) if cx[j]<=d] or [0]); return cl[min(k,len(cl)-1)]
oseg=[osm_cls((ox[i]+ox[i+1])/2) for i in range(len(ox)-1)]
og=[abs(oy[i]-oy[i+1])/(ox[i+1]-ox[i])*100 for i in range(len(ox)-1)]
pu=np.array(t.transform(pts[:,0],pts[:,1])).T; hdiff=oy-samp(A,*pu.T)
# ---- lidar along the same line
scale=ox[-1]/ln.length
def along(step):
    d=np.arange(0,ln.length,step); d=np.r_[d,ln.length] if ln.length-d[-1]>step*0.2 else np.r_[d[:-1],ln.length]
    p=np.array([ln.interpolate(s).coords[0] for s in d]); z=samp(A,*p.T); x=d*scale
    g=[abs(z[i]-z[i+1])/(x[i+1]-x[i])*100 for i in range(len(x)-1)]
    return p,x,z,g
p5,d5,z5,g5=along(5.0)
# 10 m window sliding 1 m at a time: each 1 m piece of the run gets the grade across the 10 m centred on it
Ld=ln.length; dh=np.r_[np.arange(0,Ld,0.5),Ld]; ph=np.array([ln.interpolate(s_).coords[0] for s_ in dh]); zh=samp(A,*ph.T)
zf=lambda m:np.interp(m,dh,zh)
def win_grade(c,w=10.0):
    lo=np.clip(c-w/2,0,max(Ld-w,0)); hi=np.minimum(lo+w,Ld); return np.abs(zf(lo)-zf(hi))/((hi-lo)*scale)*100
x1=np.r_[np.arange(0,Ld,1.0),Ld]; c1m=(x1[:-1]+x1[1:])/2
gsl=win_grade(c1m); csl=[gcls(g) for g in gsl]; z1=zf(x1)
x10=x1*scale; z10=z1; g10=list(gsl); c10=csl
l10_g5=list(win_grade((d5[:-1]+d5[1:])/2/scale)); l10_c5=[gcls(g) for g in l10_g5]
mid=[(d5[i]+d5[i+1])/2 for i in range(len(d5)-1)]
tang=np.gradient(p5,axis=0); tang/=np.linalg.norm(tang,axis=1)[:,None]; nrm=np.c_[-tang[:,1],tang[:,0]]
Zc=gaussian_filter(A,2.5); gy,gx=np.gradient(Zc); fcv=samp(np.hypot(gx,gy)*100,*p5.T)
cg=[float((fcv[i]+fcv[i+1])/2) for i in range(len(d5)-1)]; cseg=[gcls(g) for g in cg]
Zs=gaussian_filter(A,1.5); gy,gx=np.gradient(Zs); SP=np.hypot(gx,gy)*100
fall=np.max([samp(SP,*(p5+o*nrm).T) for o in np.arange(-12,13,2)],0)
fg=[float(max(fall[i],fall[i+1])) for i in range(len(d5)-1)]; fseg=[gcls(g) for g in fg]
oseg5=[osm_cls(m) for m in mid]
# ---- hillshade image
c0,r0=[int(v) for v in ~T*(xy[:,0].min()-pad, xy[:,1].max()+pad)]; c1,r1=[int(v) for v in ~T*(xy[:,0].max()+pad, xy[:,1].min()-pad)]
gy2,gx2=np.gradient(gaussian_filter(A,0.7)); az,alt=np.radians(315),np.radians(40)
sl=np.arctan(np.hypot(gx2,gy2)); asp=np.arctan2(-gx2,gy2)
hs=np.clip(np.sin(alt)*np.cos(sl)+np.cos(alt)*np.sin(sl)*np.cos(az-asp),0,1)
im=Image.fromarray((np.clip(0.30+0.70*hs,0,1)[r0:r1,c0:c1]*255).astype(np.uint8)).convert('RGB')
if im.width>1400: im=im.resize((im.width*2//3,im.height*2//3),Image.LANCZOS)
im.save(f'{outdir}/{slug}.webp','WEBP',quality=80)
def tosvg(q):
    c,r=~T*(q[:,0],q[:,1]); return [[round(float(a-c0),1),round(float(b-r0),1)] for a,b in zip(c,r)]
st={'osm':dict(share=share(ox,oseg),maxdeg=round(deg(max(og)),1),max=round(max(og),1),at=round(float(ox[int(np.argmax(og))]))),
    'l10':dict(share=share(x10,c10),maxdeg=round(deg(max(g10)),1),max=round(max(g10),1),at=round(float(c1m[int(np.argmax(g10))]*scale))),
    'fc':dict(share=share(d5,cseg),maxdeg=round(deg(max(cg)),1),max=round(max(cg),1)),
    'fall':dict(share=share(d5,fseg),maxdeg=round(deg(max(fg)),1),max=round(max(fg),1),at=round(float(d5[int(np.argmax(fg))])))}
R1=lambda a:[round(float(v),1) for v in a]
out=dict(slug=slug,label=label,name=props['name'],id=oid,way=[s['id'] for s in props['sources']],rating=props.get('difficulty'),
  len=round(float(ox[-1])),top=round(float(oy[0]),1),bot=round(float(oy[-1]),1),hdiff=round(float(abs(hdiff).max()),2),hmean=round(float(hdiff.mean()),2),
  W=c1-c0,H=r1-r0,pts=tosvg(p5),d=R1(d5),zl=[round(float(v),2) for v in z5],
  osm=dict(x=R1(ox),y=[float(v) for v in oy],c=oseg,g=R1(og),c5=oseg5),
  l10=dict(c=l10_c5,g=R1(l10_g5),x=R1(x10),y=[round(float(v),2) for v in z10],cs=c10,gs=R1(g10)),
  fc=dict(c=cseg,g=R1(cg)),fall=dict(c=fseg,g=R1(fg)),st=st)
json.dump(out,open(f'{outdir}/{slug}.json','w'),separators=(',',':'))
print(slug, json.dumps({k:out[k] for k in ['len','top','bot','hdiff','hmean','rating']}), json.dumps(st))
