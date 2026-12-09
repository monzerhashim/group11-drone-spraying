"""Experiment driver. Writes run-level CSV/JSON into results/.

python experiments.py layouts             # build data/layouts.json (needs shapely)
python experiments.py bounds              # E5: lower bound with/without the window, every case
python experiments.py main     --workers 2 # E1: method comparison
python experiments.py params   --workers 2 # E2: parameter sensitivity
python experiments.py ablation --workers 2 # E3: which part of the bottleneck-aware variants matters
python experiments.py exact    --workers 2 # E4: small cases with exact optima
python experiments.py upgrade             # E6: certified depot-upgrade illustration
Add --quick to any command for a reduced smoke-test grid.
"""
import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter

from algorithms import solve
from certify import certify
from instances import RESOURCE, materialize, real_layout, synthetic

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUT = ROOT / 'results'
METHODS = ['Greedy', 'ILS', 'GA-F', 'GA-A', 'GA-AOS', 'GA-BA', 'ACO-F', 'ACO-A', 'ACO-BA']
BUDGET = 4000
SEEDS = (11, 12, 13)


def build_layouts():
    rows = []
    for key in ('RPG01', 'RPG02', 'RPG03', 'RPG04'):
        rows.append(real_layout(key, DATA / 'ign_2023' / f'{key}.geojson'))
    for i, n in enumerate((32, 64, 128)):
        for k, fam in enumerate(('contiguous', 'dispersed')):
            for rep in range(2):
                rows.append(synthetic(f'G{n}{fam[0]}{rep}', n, 41000 + 1000 * i + 100 * k + rep, fam, 'main'))
    for n in (6, 7):
        for k, fam in enumerate(('contiguous', 'dispersed')):
            for rep in range(2):
                rows.append(synthetic(f'S{n}{fam[0]}{rep}', n, 52000 + 100 * n + 10 * k + rep, fam, 'small'))
    # four further 128-block layouts (added after review to widen the largest size class)
    for k, fam in enumerate(('contiguous', 'dispersed')):
        for rep in (2, 3):
            rows.append(synthetic(f'G128{fam[0]}{rep}', 128, 41000 + 1000 * 2 + 100 * k + rep, fam, 'main'))
    (DATA / 'layouts.json').write_text(json.dumps(rows, indent=1))
    return rows


def load_layouts():
    return json.loads((DATA / 'layouts.json').read_text())


def case(layout, regime, drones=3):
    ins = materialize(layout, regime, drones=drones)
    return ins, certify(ins), certify(ins, window=False)


def job(args):
    lid, n, regime, method, seed, budget, params, drones, layout = args
    ins, c, _ = case(layout, regime, drones)
    r = solve(ins, method, seed, budget, lb=c['lb'], profile=c['profile'], slots=c['slots'],
              window=c['window_s'], **params)
    tag = ','.join(f'{k}={v}' for k, v in sorted(params.items()) if k != 'request_cap') or 'default'
    return dict(layout=lid, n=n, regime=regime, method=method, seed=seed, params=tag,
                lb=c['lb'], makespan=r['makespan'],
                gap_pct=round(100 * (r['makespan'] - c['lb']) / r['makespan'], 4),
                evals=r['evals'], wall_s=round(r['wall_s'], 4), sorties=r['sorties'],
                recharges=r['recharges']), dict(key=f'{lid}|{regime}|{method}|{seed}|{tag}', trace=r['trace'])


def run(jobs, name, workers):
    OUT.mkdir(exist_ok=True)
    t = perf_counter()
    rows, traces = [], []
    with Pool(workers) as pool:
        for i, (row, tr) in enumerate(pool.imap_unordered(job, jobs, chunksize=1)):
            rows.append(row)
            traces.append(tr)
            if (i + 1) % 100 == 0:
                print(f'{name}: {i + 1}/{len(jobs)} runs, {perf_counter() - t:.0f}s', flush=True)
    rows.sort(key=lambda r: (r['layout'], r['regime'], r['method'], r['params'], r['seed']))
    with open(OUT / f'{name}_runs.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / f'{name}_traces.json').write_text(json.dumps(traces))
    print(f'{name}: wrote {len(rows)} runs in {perf_counter() - t:.0f}s')


def main_jobs(quick):
    L = [l for l in load_layouts() if not l['id'].startswith('S')]
    if quick:
        L = L[:2]
    seeds = SEEDS[:1] if quick else SEEDS
    return [(l['id'], len(l['blocks']), reg, m, s, BUDGET, {}, 3, l)
            for l in L for reg in RESOURCE for m in METHODS for s in seeds
            if not (m == 'Greedy' and s != seeds[0])]


PARAM_GRID = {
    'GA-F': [dict(pop=p, pm=m) for p in (20, 60) for m in (0.1, 0.5)],
    'GA-A': [dict(pop=p) for p in (20, 60)],
    'GA-BA': [dict(pop=p) for p in (20, 60)],
    'ACO-F': [dict(ants=a, rho=r) for a in (10, 30) for r in (0.02, 0.2)],
    'ACO-A': [dict(ants=a, rho=r) for a in (10, 30) for r in (0.02, 0.2)],
    'ACO-BA': [dict(ants=a, rho=r) for a in (10, 30) for r in (0.02, 0.2)],
}


ABLATION = ('ACO-BA-ops', 'ACO-BA-cut', 'ACO-AOS', 'ACO-BA-nodual', 'GA-BA-nodual')


def ablation_jobs(quick):
    L = [l for l in load_layouts() if not l['id'].startswith('S')]
    if quick:
        L = L[:1]
    return [(l['id'], len(l['blocks']), reg, m, s, BUDGET, {}, 3, l)
            for l in L for reg in RESOURCE for m in ABLATION
            for s in (SEEDS[:1] if quick else SEEDS)]


def param_jobs(quick):
    keep = ('RPG01', 'RPG03', 'G64c0', 'G64d0', 'G128c0', 'G128d0')
    L = [l for l in load_layouts() if l['id'] in keep]
    regs = ('mixed', 'crew-limited')
    if quick:
        L, regs = L[:1], regs[:1]
    return [(l['id'], len(l['blocks']), reg, m, s, BUDGET, p, 3, l)
            for l in L for reg in regs for m, grid in PARAM_GRID.items() for p in grid
            for s in (SEEDS[:1] if quick else SEEDS)]


def exact_cases(quick):
    """Proven optima with the complete-route CP-SAT model (full-rate charging)."""
    from power_exact import solve as cp_solve
    OUT.mkdir(exist_ok=True)
    L = [l for l in load_layouts() if l['id'].startswith('S')]
    if quick:
        L = L[:1]
    rows = []
    for l in L:
        for reg in RESOURCE:
            ins, c, c0 = case(l, reg, drones=2)
            t = perf_counter()
            ex = cp_solve(ins, 2 * ins.chargers, (2,), timeout=120)
            rows.append(dict(layout=l['id'], n=len(l['blocks']), regime=reg, status=ex.status,
                             optimum=ex.plan.makespan if ex.plan else '',
                             solver_bound=round(ex.bound, 3), lb=c['lb'], lb_nowindow=c0['lb'],
                             seconds=round(perf_counter() - t, 2)))
            print(rows[-1], flush=True)
    with open(OUT / 'exact_optima.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def exact_jobs(quick):
    L = [l for l in load_layouts() if l['id'].startswith('S')]
    if quick:
        L = L[:1]
    return [(l['id'], len(l['blocks']), reg, m, s, 1500, {'request_cap': 25}, 2, l)
            for l in L for reg in RESOURCE for m in METHODS for s in SEEDS
            if not (m == 'Greedy' and s != SEEDS[0])]


def bounds():
    """E4: bound components on every main case (no search involved)."""
    from global_bound import Workload
    rows = []
    for l in load_layouts():
        drones = 2 if l['id'].startswith('S') else 3
        for reg in RESOURCE:
            ins = materialize(l, reg, drones=drones)
            t = perf_counter()
            c, c0 = certify(ins), certify(ins, window=False)
            w = Workload(ins)
            rows.append(dict(layout=l['id'], n=len(l['blocks']), regime=reg, lb=c['lb'],
                             lb_nowindow=c0['lb'], min_sorties=c['min_sorties'], packs=ins.packs,
                             window_s=c['window_s'], seconds=round(perf_counter() - t, 3),
                             binding=['drone', 'crew', 'charger', 'pack'][max(range(4), key=lambda i: c['profile'][i])]))
    OUT.mkdir(exist_ok=True)
    with open(OUT / 'bounds.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'bounds: {len(rows)} cases')


def upgrade(quick, out='upgrade.csv'):
    """E6: which upgrade helps most? GA-BA schedules (warm-started) and certified lower bounds.

    Designs are solved from smallest to largest. Each design's search is seeded with the best
    solutions of every design it contains, and its reported upper bound is the best schedule
    over itself and those designs: a schedule feasible for a design stays feasible after any
    upgrade, so the reported value can never increase with resources.
    """
    L = {l['id']: l for l in load_layouts()}
    base = dict(drones=3, packs=3, chargers=1, workers=1)
    steps = {'base': {}, '+drone': dict(drones=4), '+pack': dict(packs=4), '+charger': dict(chargers=2),
             '+worker': dict(workers=2), '+pack+charger': dict(packs=4, chargers=2)}
    rows = []
    from instances import BASE
    from spray_core import Instance
    for lid in (('RPG01',) if quick else ('RPG01', 'RPG02', 'G64c0', 'G128d0')):
        done = {}
        for name, ch in steps.items():
            res = {**base, **ch}
            data = dict(BASE, blocks=L[lid]['blocks'], depot=L[lid]['depot'], **res)
            ins = Instance.from_dict(data)
            c = certify(ins)
            subs = [d for d, (r0, _, _) in done.items() if all(r0[k] <= res[k] for k in res)]
            init = [s for d in subs for s in done[d][2]]
            runs = [solve(ins, 'GA-BA', s, BUDGET, lb=c['lb'], profile=c['profile'], slots=c['slots'],
                          window=c['window_s'], init=init) for s in SEEDS[:2]]
            own = min(r['makespan'] for r in runs)
            best = min([own] + [done[d][1] for d in subs])
            done[name] = (res, best, [r['solution'] for r in runs])
            rows.append(dict(layout=lid, n=len(L[lid]['blocks']), design=name, **res, lb=c['lb'],
                             search_ub=own, ub=best, gap_pct=round(100 * (best - c['lb']) / best, 3)))
            print(rows[-1], flush=True)
    with open(OUT / out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['layouts', 'main', 'params', 'ablation', 'exact', 'bounds', 'upgrade'])
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    if a.what == 'layouts':
        print([(r['id'], len(r['blocks'])) for r in build_layouts()])
    elif a.what == 'main':
        run(main_jobs(a.quick), 'main' + ('_quick' if a.quick else ''), a.workers)
    elif a.what == 'params':
        run(param_jobs(a.quick), 'params' + ('_quick' if a.quick else ''), a.workers)
    elif a.what == 'ablation':
        run(ablation_jobs(a.quick), 'ablation' + ('_quick' if a.quick else ''), a.workers)
    elif a.what == 'exact':
        exact_cases(a.quick)
        run(exact_jobs(a.quick), 'small' + ('_quick' if a.quick else ''), a.workers)
    elif a.what == 'bounds':
        bounds()
    elif a.what == 'upgrade':
        upgrade(a.quick)
