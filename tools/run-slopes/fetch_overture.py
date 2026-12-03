"""List a resort's run and lift lines from Overture Maps (OSM data) inside a lon/lat box.
usage: python3 fetch_overture.py <out.json>   (box B below is Breckenridge)"""
import pyarrow.dataset as ds, pyarrow.fs as pfs, pyarrow.compute as pc, shapely, json, sys, collections
fs=pfs.S3FileSystem(anonymous=True, region='us-west-2')
B=(-106.14,39.43,-106.02,39.52)
out={}
for theme,typ in [('base','land_use'),('base','infrastructure'),('transportation','segment')]:
    d=ds.dataset(f'overturemaps-us-west-2/release/2026-11-18.0/theme={theme}/type={typ}/', filesystem=fs, format='parquet')
    f=(pc.field('bbox','xmax')>B[0])&(pc.field('bbox','xmin')<B[2])&(pc.field('bbox','ymax')>B[1])&(pc.field('bbox','ymin')<B[3])
    cols=['id','names','geometry','sources','class','subtype']
    t=d.to_table(filter=f, columns=cols).to_pylist()
    cnt=collections.Counter((r['subtype'],r['class']) for r in t)
    print(typ, len(t), [k for k in cnt if any(w in str(k).lower() for w in ['lift','aerial','gondola','ski','piste','downhill','winter','cable','chair','rope','platter','carpet','t-bar','drag'])])
    keep=[]
    for r in t:
        k=f"{r['subtype']}|{r['class']}".lower()
        if any(w in k for w in ['lift','aerial','gondola','winter','downhill','cable','chair','platter','carpet','drag','rope','t_bar','tbar']):
            g=shapely.from_wkb(r['geometry'])
            keep.append(dict(sub=r['subtype'],cls=r['class'],name=(r['names'] or {}).get('primary'),src=[s.get('record_id') for s in r['sources']],geo=json.loads(shapely.to_geojson(g))))
    out[typ]=keep
json.dump(out,open(sys.argv[1],'w'))
for k,v in out.items(): print(k,len(v),collections.Counter((x['sub'],x['cls']) for x in v))
