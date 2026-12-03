# Run slopes on 1 m lidar

Rebuilds OpenSkiMap's slope colouring for a ski run on USGS 3DEP 1 m bare-earth lidar,
and puts it beside OpenSkiMap's own result.

## Colour scale (the rule for this project)

Grade is drop ÷ horizontal distance.

| Colour | Grade | Roughly |
|---|---|---|
| Grey | under 5% | under 3° |
| Green | 5–25% | 3–14° |
| Blue | 25–40% | 14–22° |
| Black | 40–75% | 22–37° |
| **Red** | **75% and over** | **37° and steeper** |

This is OpenSkiMap's North American downhill scale with one change: anything at 75% or more
is Red. OpenSkiMap itself keeps Black up to 100% and uses Orange above that; the "OpenSkiMap"
panel still uses OpenSkiMap's own scale so it matches openskimap.org. The rule lives in
`UPDATED_SCALE` in `build_run.py`.

## Method

- **OpenSkiMap panel**: the run's stored elevation profile from
  `api.openskimap.org/features/openskimap/<id>.geojson`, graded the way openskimap.org does it
  (`openskimap_method.py`): one grade per ~25 m step, then neighbouring steps merged in pairs,
  keeping the harder grade, until at most 50 remain.
- **Updated panel, default**: a 10 m window sliding 1 m at a time. Each metre of the run is
  graded by the drop across the 10 m centred on it (clamped to a full 10 m at both ends),
  with elevation read from the raw 1 m lidar along OpenSkiMap's run line. No merging.
- **Fall line at the line**: slope magnitude of the lidar after a Gaussian blur (σ 2.5 m),
  every 5 m along the line.
- **Steepest within 12 m**: slope magnitude (σ 1.5 m blur), the maximum of 13 points across
  a 24 m band centred on the line, every 5 m. An upper bound, not where people ski.

## Running it

```bash
curl -s -o work/osk/<id>.geojson https://api.openskimap.org/features/openskimap/<id>.geojson
```

```bash
python3 build_run.py work <id> <slug> "<label>" out
```

Needs `numpy scipy rasterio pyproj shapely pillow`. The lidar tiles come from
`prd-tnm.s3.amazonaws.com` (USGS project `CO_Central_Western_2016`, the newest USGS survey
over Breckenridge); other resorts need their own 3DEP project name in `build_run.py`.

## Whole-resort trail map (`build_area.py`, `site/`)

`site/index.html` is a clickable trail map of every downhill run at the resort, drawn on lidar
relief. Clicking a run opens the same OpenSkiMap-vs-lidar comparison. To rebuild its data:

1. List run and lift lines from Overture Maps (OSM data) inside the resort's box:

   ```bash
   python3 fetch_overture.py work/ov_breck.json
   ```

2. Fetch each run's OpenSkiMap record by OSM way, writing to `work/osk/all/way_<id>.geojson`:

   ```bash
   curl -s -o work/osk/all/way_<id>.geojson "https://api.openskimap.org/features/openstreetmap/way%2F<id>.geojson"
   ```

3. Build the map image, the run index and the per-run chart data next to `site/index.html`:

   ```bash
   python3 build_area.py work site
   ```

Runs west of `WEST_LIMIT` (Copper Mountain) are left out. Runs that OpenSkiMap does not link to
the ski area are kept and flagged. Area runs (polygons) have no OpenSkiMap profile, so the site
shows the lidar slope distribution over the area instead.
