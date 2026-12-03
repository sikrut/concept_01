"""Build the whole-resort trail map data: every downhill run of a ski area, OpenSkiMap vs 1 m lidar.

usage: python3 build_area.py <workdir> <outdir>

<workdir>/osk/all/*.geojson   OpenSkiMap features (api.openskimap.org/features/openstreetmap/way%2F<id>.geojson)
<workdir>/ov_breck.json        lift lines (Overture aerialway features), see README
Writes <outdir>/map.webp, <outdir>/index.json and <outdir>/runs_<n>.json (per-run chart data in chunks).
Method and colour scale: README.md (same as build_run.py).
"""
import json, glob, math, os, sys
import numpy as np, rasterio, shapely
from rasterio.merge import merge
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds
from pyproj import Transformer
from scipy.ndimage import map_coordinates, gaussian_filter, zoom
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from openskimap_method import hav, profile_points, classify, smooth, COLOR

work, outdir = sys.argv[1], os.path.abspath(sys.argv[2])
os.makedirs(outdir, exist_ok=True); os.chdir(work)
SKI_AREA = '27206747b07d41c64659c2ffd8753c554127752d'   # Breckenridge Ski Resort in OpenSkiMap
WEST_LIMIT = -106.13                                     # Copper Mountain runs lie west of this
PROJECT = 'CO_Central_Western_2016'                      # newest USGS 1 m survey over Breckenridge
MAP_RES = 2.5                                            # metres per pixel of the trail-map image
CHUNK = 25

# Updated grading scale (project rule): OpenSkiMap's North American downhill scale, plus Red at 75%+.
UPDATED_SCALE = [(5, 'grey'), (25, 'green'), (40, 'blue'), (75, 'black'), (math.inf, 'red')]
LETTER = {'grey': 'y', 'green': 'g', 'blue': 'b', 'black': 'k', 'red': 'r', 'orange': 'o'}
def gcls(g): return next(c for m, c in UPDATED_SCALE if g < m)
deg = lambda g: math.degrees(math.atan(g / 100))
t = Transformer.from_crs(4326, 26913, always_xy=True)

# ---------- features
runs = {}
for fn in sorted(glob.glob('osk/all/*.geojson')):
    f = json.load(open(fn)); p = f['properties']
    if 'downhill' not in p.get('uses', []) or p['id'] in runs: continue
    g = f['geometry']
    ring = np.array(g['coordinates'] if g['type'] == 'LineString' else g['coordinates'][0])[:, :2]
    if ring[:, 0].mean() < WEST_LIMIT: continue
    runs[p['id']] = f
ov = json.load(open('ov_breck.json'))
lifts = [r for r in ov['infrastructure'] if r['sub'] == 'aerialway' and r['geo']['type'] == 'LineString'
         and r['cls'] not in ('pylon', 'aerialway_station', 'goods')
         and np.mean([c[0] for c in r['geo']['coordinates']]) > WEST_LIMIT]
print(len(runs), 'runs,', len(lifts), 'lifts')

# ---------- lidar mosaic over everything
allxy = []
for f in runs.values():
    g = f['geometry']; ring = np.array(g['coordinates'] if g['type'] == 'LineString' else g['coordinates'][0])[:, :2]
    allxy.append(np.array(t.transform(ring[:, 0], ring[:, 1])).T)
for r in lifts:
    c = np.array(r['geo']['coordinates']); allxy.append(np.array(t.transform(c[:, 0], c[:, 1])).T)
allxy = np.vstack(allxy); pad = 300
X0 = math.floor((allxy[:, 0].min() - pad) / 10) * 10; X1 = math.ceil((allxy[:, 0].max() + pad) / 10) * 10
Y0 = math.floor((allxy[:, 1].min() - pad) / 10) * 10; Y1 = math.ceil((allxy[:, 1].max() + pad) / 10) * 10
cache = 'dem_area.tif'
if not os.path.exists(cache):
    base = f'/vsicurl/https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1m/Projects/{PROJECT}/TIFF/'
    tiles = {(tx, ty) for tx in range(int(X0 // 10000), int(X1 // 10000) + 1) for ty in range(int(Y0 // 10000) + 1, int(Y1 // 10000) + 2)}
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR'):
        srcs = [rasterio.open(base + f'USGS_one_meter_x{tx}y{ty}_{PROJECT}.tif') for tx, ty in sorted(tiles)]
        arr, tr = merge(srcs, bounds=(X0, Y0, X1, Y1), res=1.0, nodata=-9999)
        prof = srcs[0].profile; prof.update(width=arr.shape[2], height=arr.shape[1], transform=tr, nodata=-9999,
                                            compress='deflate', tiled=True, blockxsize=256, blockysize=256, dtype='float32')
        with rasterio.open(cache, 'w', **prof) as o: o.write(arr.astype('float32'))
L = rasterio.open(cache); A = L.read(1).astype('float32'); T = L.transform
assert (A > -1000).all(), 'lidar gap in area'
print('DEM', A.shape)
def slope_pct(sig):
    gy, gx = np.gradient(gaussian_filter(A, sig)); return (np.hypot(gx, gy) * 100).astype('float32')
SPc = slope_pct(2.5)   # fall line at the line
SP = slope_pct(1.5)    # steepest within 12 m
def samp(Z, x, y):
    c, r = ~T * (np.asarray(x), np.asarray(y)); return map_coordinates(Z, [np.asarray(r) - 0.5, np.asarray(c) - 0.5], order=1)
def tomap(x, y):   # UTM -> trail-map pixel
    return np.round((np.asarray(x) - X0) / MAP_RES, 1), np.round((Y1 - np.asarray(y)) / MAP_RES, 1)

# ---------- trail-map image: snow-white relief
gy, gx = np.gradient(gaussian_filter(A, 1.2)); az, alt = np.radians(315), np.radians(42)
sl = np.arctan(np.hypot(gx, gy)); asp = np.arctan2(-gx, gy)
hs = np.clip(np.sin(alt) * np.cos(sl) + np.cos(alt) * np.sin(sl) * np.cos(az - asp), 0, 1)
k = int(MAP_RES * 2); hs2 = hs[:hs.shape[0] // k * k, :hs.shape[1] // k * k].reshape(hs.shape[0] // k, k, hs.shape[1] // k, k).mean((1, 3))
hs2 = zoom(hs2, 2, order=1)
shadow = np.array([74, 92, 118]) / 255; light = np.array([250, 252, 255]) / 255
v = np.clip((hs2 - 0.15) / 0.8, 0, 1)[..., None] ** 0.8
img = (shadow * (1 - v) + light * v)
Image.fromarray((img * 255).astype(np.uint8)).save(f'{outdir}/map.webp', 'WEBP', quality=72)
MW, MH = hs2.shape[1], hs2.shape[0]
del gx, gy, sl, asp, hs, hs2, img
print('map', MW, MH)

# ---------- per-run processing
def share(x, seg):
    s = {}
    for i, c in enumerate(seg): s[c] = s.get(c, 0) + x[i + 1] - x[i]
    return {k: round(v) for k, v in s.items()}

def line_run(f):
    p = f['properties']; coords = [c[:2] for c in f['geometry']['coordinates']]
    xy = np.array(t.transform(*np.array(coords).T)).T; ln = shapely.LineString(xy); Ld = ln.length
    det, st = {}, {}
    ep = p.get('elevationProfile')
    have_osm = False
    if ep and ep.get('heights') and len(coords) > 1:
        pts, res, Lh = profile_points(coords, ep['targetResolution'])
        if len(pts) == len(ep['heights']) and len(pts) > 1:
            have_osm = True
            ox = np.r_[0, np.cumsum([hav(pts[i], pts[i + 1]) for i in range(len(pts) - 1)])]; oy = np.array(ep['heights'], float)
            raw = classify(ox, oy); sm = smooth(raw); cx = [a for a, b, d in sm]; cl = [COLOR[d] for a, b, d in sm]
            def osm_cls(d):
                kk = max([j for j in range(len(cx)) if cx[j] <= d] or [0]); return cl[min(kk, len(cl) - 1)]
            oseg = [osm_cls((ox[i] + ox[i + 1]) / 2) for i in range(len(ox) - 1)]
            og = [abs(oy[i] - oy[i + 1]) / (ox[i + 1] - ox[i]) * 100 if ox[i + 1] > ox[i] else 0 for i in range(len(ox) - 1)]
            pu = np.array(t.transform(pts[:, 0], pts[:, 1])).T; hdiff = oy - samp(A, *pu.T)
            scale = ox[-1] / Ld if Ld > 0 else 1
            det['osm'] = dict(x=[round(float(v), 1) for v in ox], y=[round(float(v), 1) for v in oy], c=''.join(LETTER[c] for c in oseg), g=[round(v, 1) for v in og])
            st['osm'] = dict(share=share(ox, oseg), maxdeg=round(deg(max(og)), 1), max=round(max(og), 1))
            st['hdiff'] = round(float(abs(hdiff).max()), 2)
    if not have_osm:
        scale = 1.0
        osm_cls = None
    # lidar: sliding 10 m window, 1 m stride
    dh = np.r_[np.arange(0, Ld, 0.5), Ld]; ph = np.array([ln.interpolate(s).coords[0] for s in dh]); zh = samp(A, *ph.T)
    zf = lambda m: np.interp(m, dh, zh); w = min(10.0, Ld)
    def win(c):
        lo = np.clip(c - w / 2, 0, max(Ld - w, 0)); hi = np.minimum(lo + w, Ld)
        return np.abs(zf(lo) - zf(hi)) / np.maximum((hi - lo) * scale, 1e-6) * 100
    x1 = np.r_[np.arange(0, Ld, 1.0), Ld]; c1 = (x1[:-1] + x1[1:]) / 2; g1 = win(c1); s1 = [gcls(g) for g in g1]
    det['l10'] = dict(scale=round(scale, 6), L=round(Ld, 2), y=[round(float(v), 1) for v in zf(x1)], c=''.join(LETTER[c] for c in s1), g=[round(float(v), 1) for v in g1])
    st['l10'] = dict(share=share(x1 * scale, s1), maxdeg=round(deg(g1.max()), 1), max=round(float(g1.max()), 1), at=round(float(c1[int(np.argmax(g1))] * scale)))
    # 5 m points: fall line modes + hover positions
    d5 = np.r_[np.arange(0, Ld, 5.0), Ld] if Ld > 5 else np.array([0, Ld])
    p5 = np.array([ln.interpolate(s).coords[0] for s in d5])
    tang = np.gradient(p5, axis=0) if len(p5) > 1 else np.array([[1.0, 0]]); tang /= np.maximum(np.linalg.norm(tang, axis=1)[:, None], 1e-9)
    nrm = np.c_[-tang[:, 1], tang[:, 0]]
    fc = samp(SPc, *p5.T); cg = [(fc[i] + fc[i + 1]) / 2 for i in range(len(d5) - 1)]
    fa = np.max([samp(SP, *(p5 + o * nrm).T) for o in np.arange(-12, 13, 2)], 0); fg = [max(fa[i], fa[i + 1]) for i in range(len(d5) - 1)]
    mx, my = tomap(*p5.T)
    det['d5'] = [round(float(v * scale), 1) for v in d5]; det['z5'] = [round(float(v), 1) for v in zf(d5)]
    det['p5'] = [[float(a), float(b)] for a, b in zip(mx, my)]
    det['fc'] = dict(c=''.join(LETTER[gcls(g)] for g in cg), g=[round(float(v), 1) for v in cg])
    det['fall'] = dict(c=''.join(LETTER[gcls(g)] for g in fg), g=[round(float(v), 1) for v in fg])
    st['fc'] = dict(share=share(d5 * scale, [gcls(g) for g in cg]), maxdeg=round(deg(max(cg)), 1), max=round(float(max(cg)), 1))
    st['fall'] = dict(share=share(d5 * scale, [gcls(g) for g in fg]), maxdeg=round(deg(max(fg)), 1), max=round(float(max(fg)), 1), at=round(float(d5[int(np.argmax(fg))] * scale)))
    # trail-map drawing: points every 10 m with OpenSkiMap and updated colours per segment
    d10 = np.r_[np.arange(0, Ld, 10.0), Ld] if Ld > 10 else np.array([0, Ld])
    p10 = np.array([ln.interpolate(s).coords[0] for s in d10]); qx, qy = tomap(*p10.T)
    mids = (d10[:-1] + d10[1:]) / 2
    upd = ''.join(LETTER[gcls(g)] for g in win(mids))
    osmc = ''.join(LETTER[osm_cls(m * scale)] for m in mids) if osm_cls else ''
    top = float(zf(0)); bot = float(zf(Ld))
    entry = dict(id=p['id'], name=p.get('name'), rating=p.get('difficulty'), kind='line',
                 linked=any(s['properties']['id'] == SKI_AREA for s in p.get('skiAreas', [])),
                 way=[s['id'] for s in p.get('sources', [])], len=round(float(Ld * scale)),
                 top=round(float(det['osm']['y'][0]) if have_osm else top, 1), bot=round(float(det['osm']['y'][-1]) if have_osm else bot, 1),
                 st=st, pts=[[float(a), float(b)] for a, b in zip(qx, qy)], cu=upd, co=osmc)
    return entry, det

def area_run(f):
    p = f['properties']; ring = np.array(f['geometry']['coordinates'][0])[:, :2]
    xy = np.array(t.transform(ring[:, 0], ring[:, 1])).T; poly = shapely.Polygon(xy)
    win_ = from_bounds(*poly.bounds, transform=T).round_offsets().round_lengths()
    r0, c0 = int(win_.row_off), int(win_.col_off); h, w = int(win_.height), int(win_.width)
    sub = SPc[r0:r0 + h, c0:c0 + w]; tr = rasterio.windows.transform(win_, T)
    m = ~geometry_mask([shapely.geometry.mapping(poly)], out_shape=sub.shape, transform=tr)
    vals = sub[m]; sh = {}
    for v_ in vals: sh[gcls(v_)] = sh.get(gcls(v_), 0) + 1
    tot = max(len(vals), 1); mx, my = tomap(*xy.T)
    za = A[r0:r0 + h, c0:c0 + w][m]
    return dict(id=p['id'], name=p.get('name'), rating=p.get('difficulty'), kind='area',
                linked=any(s['properties']['id'] == SKI_AREA for s in p.get('skiAreas', [])),
                way=[s['id'] for s in p.get('sources', [])], area=round(float(poly.area)),
                top=round(float(za.max()), 1), bot=round(float(za.min()), 1),
                st=dict(area=dict(share={k: round(v / tot * 100, 1) for k, v in sh.items()}, maxdeg=round(deg(float(np.percentile(vals, 99))), 1),
                                  p95=round(deg(float(np.percentile(vals, 95))), 1), median=round(deg(float(np.median(vals))), 1))),
                ring=[[float(a), float(b)] for a, b in zip(mx, my)])

index, details = [], []
for i, (rid, f) in enumerate(sorted(runs.items(), key=lambda kv: (kv[1]['properties'].get('name') or '~', kv[0]))):
    if f['geometry']['type'] == 'LineString':
        e, d = line_run(f); e['chunk'] = len(details) // CHUNK; details.append((rid, d)); index.append(e)
    else:
        index.append(area_run(f))
for k in range(0, len(details), CHUNK):
    json.dump({rid: d for rid, d in details[k:k + CHUNK]}, open(f'{outdir}/runs_{k // CHUNK}.json', 'w'), separators=(',', ':'))
lift_out = []
for r in lifts:
    c = np.array(r['geo']['coordinates']); x, y = t.transform(c[:, 0], c[:, 1]); mx, my = tomap(x, y)
    lift_out.append(dict(name=r['name'], cls=r['cls'], pts=[[float(a), float(b)] for a, b in zip(mx, my)]))
meta = dict(W=MW, H=MH, res=MAP_RES, origin=[X0, Y1], crs='EPSG:26913', ski_area='Breckenridge Ski Resort', project=PROJECT,
            scale=[list(s) if s[0] != math.inf else [None, s[1]] for s in UPDATED_SCALE])
json.dump(dict(meta=meta, runs=index, lifts=lift_out), open(f'{outdir}/index.json', 'w'), separators=(',', ':'))
print('runs', len(index), 'line', len(details), 'chunks', math.ceil(len(details) / CHUNK), 'lifts', len(lift_out))
