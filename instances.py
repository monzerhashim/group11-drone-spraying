"""Frozen layout design and optional anonymous download from the IGN RPG WFS."""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from math import ceil, cos, pi, radians, sin, sqrt
from pathlib import Path
from random import Random
from urllib.parse import urlencode
from urllib.request import urlopen

from spray_core import Instance

BASE = dict(drones=3, packs=4, chargers=2, workers=2, tank=20,
            usable_energy=round(15.5*52.22*.8, 2), speed=7.0,
            cruise_energy_per_m=2300/3600/7, flight_overhead=25,
            energy_overhead=28, prep_fixed=75, refill_rate=.30, removal=45,
            cooling=45, charge_rate=15.5*52.22/(10.5*60))
# Windows specified before observing algorithm results, each center defines a hypothetical depot.
SITES = {'RPG01': (1.9285, 48.2300), 'RPG02': (1.6710, 48.1570),
         'RPG03': (2.0600, 48.3890), 'RPG04': (1.8500, 48.0590)}
RESOURCE = {'power-limited': (3, 1, 3, .85, 1.),
            'crew-limited': (8, 3, 1, 1., 1.60),
            'mixed': (3, 1, 1, 1., 1.),
            'headroom': (12, 3, 3, 1., .75)}


def area_block(name, x, y, square_m):
    ha = square_m / 10000
    service = ceil(3600 * ha / 5.0)  # net productivity assumption, ha/h
    return dict(name=name, x=round(x, 2), y=round(y, 2), liquid=round(16*ha, 5),
                service=service, energy=round(3600*service/3600, 5))


def synthetic(name, n, seed, family, role):
    rng = Random(seed)
    theta = rng.uniform(-pi/4, pi/4)
    size = ceil(sqrt(n))
    rows = []
    for k in range(n):
        if family == 'contiguous':
            # Non-overlapping 68 m grid cells; actual strip area is at most 62 x 62 m.
            x, y = 90 + (k % size)*68, 80 + (k // size)*68
        else:
            cluster, local = k % 3, k // 3
            cx, cy = ((155, 85), (405, 430), (735, 170))[cluster]
            x, y = cx + (local % 4)*68, cy + (local // 4)*68
        area = rng.uniform(41, 62) * rng.uniform(44, 62)
        rows.append(area_block(f'B{k+1:02}', x*cos(theta)-y*sin(theta), x*sin(theta)+y*cos(theta), area))
    return dict(id=name, source=family, split=role, seed=seed, depot=[0, 0], blocks=rows)


def wfs_url(lon, lat):
    return 'https://data.geopf.fr/wfs/ows?' + urlencode(dict(SERVICE='WFS', VERSION='2.0.0',
        REQUEST='GetFeature', TYPENAMES='RPG.2023:parcelles_graphiques',
        BBOX=f'{lon-.006:.6f},{lat-.004:.6f},{lon+.006:.6f},{lat+.004:.6f},CRS:84',
        SRSNAME='CRS:84', OUTPUTFORMAT='application/json', COUNT=100))


def fetch_snapshot(folder):
    folder.mkdir(exist_ok=True, parents=True)
    for key, (lon, lat) in SITES.items():
        with urlopen(wfs_url(lon, lat), timeout=20) as reply:
            data = reply.read()
        assert json.loads(data)['type'] == 'FeatureCollection'
        (folder / f'{key}.geojson').write_bytes(data)


def real_layout(key, filename):
    from shapely.geometry import shape, box
    from shapely.ops import transform
    lon, lat = SITES[key]
    dx, dy = (pi/180)*6371008.8*cos(radians(lat)), (pi/180)*6371008.8
    raw = filename.read_bytes()
    features = json.loads(raw)['features']
    candidate = []
    for f in features:
        geom = transform(lambda x, y, z=None: ((x-lon)*dx, (y-lat)*dy), shape(f['geometry'])).buffer(0)
        if geom.is_empty or not 14500 <= geom.area <= 73000:
            continue
        rp = geom.representative_point()
        candidate.append((rp.distance(box(0, 0, 0, 0).centroid), f['id'], geom))

    def segment(g):
        if g.area <= 4100:
            return [g]
        x0,y0,x1,y1 = g.bounds
        if x1-x0 >= y1-y0:
            half = (x0+x1)/2
            tiles = (box(x0-1,y0-1,half,y1+1), box(half,y0-1,x1+1,y1+1))
        else:
            half = (y0+y1)/2
            tiles = (box(x0-1,y0-1,x1+1,half), box(x0-1,half,x1+1,y1+1))
        pieces = [g.intersection(t) for t in tiles]
        return [y for p in pieces if p.area > 1e-7 for y in segment(p)]

    parcels, blocks = [], []
    for _, fid, geom in sorted(candidate, key=lambda t: t[:2]):
        sub = segment(geom)
        # No area disappears: the benchmark either includes a whole parcel or excludes it.
        if not all(180 <= g.area <= 4100 for g in sub) or len(blocks) + len(sub) > 30:
            continue
        assert abs(sum(g.area for g in sub) - geom.area) < .02
        parcels.append(fid)
        for section in sub:
            p = section.representative_point()
            blocks.append(area_block(f'B{len(blocks)+1:02}', p.x, p.y, section.area))
        if len(blocks) >= 15:
            break
    if len(blocks) < 8:
        raise ValueError(f'{key}: fewer than eight blocks under locked parcel rules')
    return dict(id=key, source='IGN RPG 2023', split='holdout', depot=[0, 0], blocks=blocks,
                query_url=wfs_url(lon,lat), raw_sha256=sha256(raw).hexdigest(), parcels=parcels)


def materialize(layout, regime='mixed', overrides=None, *, drones=3):
    p,c,w,rate,staff = RESOURCE[regime]
    data = dict(BASE, blocks=layout['blocks'], depot=layout['depot'], drones=drones, packs=p, chargers=c,
                workers=w, charge_rate=BASE['charge_rate']*rate,
                prep_fixed=ceil(BASE['prep_fixed']*staff), removal=ceil(BASE['removal']*staff),
                refill_rate=BASE['refill_rate']/staff)
    data.update(overrides or {})
    return Instance.from_dict(data)


def build(folder):
    rows = []
    for i, n in enumerate([14, 22, 30]):
        for k, fam in enumerate(['contiguous', 'dispersed']):
            rows.append(synthetic(f'T{i}{k}', n, 1771+31*i+k, fam, 'tuning'))
    for i, n in enumerate([12, 22, 32]):
        for k, fam in enumerate(['contiguous', 'dispersed']):
            for rep in range(2):
                rows.append(synthetic(f'H{i}{k}{rep}', n, 9691+i*101+k*37+rep, fam, 'holdout'))
    for i, fam in enumerate(['contiguous','dispersed']):
        for rep in range(2):
            rows.append(synthetic(f'E{i}{rep}', 6, 6089+i*313+rep, fam, 'exact'))
    for key in SITES:
        f = folder / f'{key}.geojson'
        if f.exists():
            rows.append(real_layout(key, f))
    for line in rows:
        materialize(line)
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--fetch', action='store_true')
    arg = ap.parse_args()
    folder = Path(__file__).resolve().parent
    if arg.fetch:
        fetch_snapshot(folder/'ign_2023')
    rows = build(folder/'ign_2023')
    (folder/'benchmark_layouts.json').write_text(json.dumps(rows, indent=2))
    print([(r['id'], len(r['blocks'])) for r in rows])
