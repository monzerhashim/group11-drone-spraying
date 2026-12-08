"""Summaries, paired bootstrap intervals, figures and LaTeX numbers from results/*.csv."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parent
RES = ROOT / 'results'
FIG = ROOT / 'paper' / 'figures'
ORDER = ['Greedy', 'ILS', 'GA-F', 'GA-A', 'GA-AOS', 'GA-BA', 'ACO-F', 'ACO-A', 'ACO-BA']


def read(name):
    with open(RES / name) as f:
        return list(csv.DictReader(f))


def mean(x):
    x = list(x)
    return sum(x) / len(x) if x else float('nan')


def per_case(rows, key='gap_pct'):
    """Average seeds within (layout, regime, method[, params])."""
    d = defaultdict(list)
    for r in rows:
        d[(r['layout'], r['regime'], r['method'], r.get('params', 'default'))].append(float(r[key]))
    return {k: mean(v) for k, v in d.items()}


def paired(rows, a, b, *, key='gap_pct', filt=None, reps=4000, seed=7):
    """Mean of (b - a) over cases; positive => a better (lower). Layout-clustered bootstrap."""
    pc = per_case(rows, key)
    diffs = defaultdict(list)
    for (lay, reg, m, p), v in pc.items():
        if m != a or (filt and not filt(lay, reg)):
            continue
        other = pc.get((lay, reg, b, p)) or pc.get((lay, reg, b, 'default'))
        if other is not None:
            diffs[lay].append(other - v)
    lays = sorted(diffs)
    flat = [x for l in lays for x in diffs[l]]
    if not flat:
        return None
    rng = Random(seed)
    boots = []
    for _ in range(reps):
        sample = [x for l in (rng.choice(lays) for _ in lays) for x in diffs[l]]
        boots.append(mean(sample))
    boots.sort()
    wins = sum(x > 1e-9 for x in flat)
    ties = sum(abs(x) <= 1e-9 for x in flat)
    return dict(mean=mean(flat), lo=boots[int(.025 * reps)], hi=boots[int(.975 * reps) - 1],
                wins=wins, ties=ties, n=len(flat), clusters=len(lays))


def size_class(n):
    n = int(n)
    return 'real' if n < 32 else str(n)


# ------------------------------------------------------------------ figures
COLORS = {'F': '#257de0', 'A': '#00b894', 'AOS': '#6a4ce2', 'BA': '#f47230', 'ILS': '#8a8a8a'}
STYLE = {'F': ('--', 's'), 'A': (':', '^'), 'AOS': ('-.', 'D'), 'BA': ('-', 'o'), 'ILS': ('-', None)}


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6',
                         'grid.linewidth': 0.6, 'axes.edgecolor': '#666666', 'legend.frameon': False,
                         'pdf.fonttype': 42})
    return plt


def anytime(name='main', prefix='G128', grid=None):
    rows = read(f'{name}_runs.csv')
    traces = json.loads((RES / f'{name}_traces.json').read_text())
    lb = {(r['layout'], r['regime']): int(r['lb']) for r in rows}
    grid = grid or list(range(100, 4001, 100))
    out = defaultdict(lambda: defaultdict(list))
    for t in traces:
        lay, reg, m, s, p = t['key'].split('|')
        if not lay.startswith(prefix) or m == 'Greedy':
            continue
        L, tr, i, cur = lb[(lay, reg)], t['trace'], 0, None
        for g in grid:
            while i < len(tr) and tr[i][0] <= g:
                cur = tr[i][1]
                i += 1
            if cur is not None:
                out[m][g].append((lay, reg, 100 * (cur - L) / cur))
    return grid, out


def fig_anytime(path=None):
    plt = _plt()
    grid, out = anytime()
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.75), sharey=True)
    for ax, fam in zip(axes, ('GA', 'ACO')):
        ils = [mean(v for *_, v in out['ILS'][g]) for g in grid]
        ax.plot(grid, ils, color=COLORS['ILS'], lw=1.2, label='ILS')
        for var in ('F', 'A', 'AOS', 'BA'):
            m = f'{fam}-{var}'
            if m not in out:
                continue
            y = [mean(v for *_, v in out[m][g]) for g in grid]
            ls, mk = STYLE[var]
            ax.plot(grid, y, color=COLORS[var], lw=1.4, ls=ls, marker=mk, markevery=8, ms=3.5, label=var)
        ax.set_title(f'{fam} (128 blocks)', fontsize=8)
        ax.set_xlabel('Decoder evaluations')
        ax.set_xticks([1000, 2000, 3000, 4000])
        ax.set_xticklabels(['1k', '2k', '3k', '4k'])
        ax.legend(fontsize=6.5, loc='upper right', handlelength=2.2)
    axes[0].set_ylabel('Certified gap (%)')
    axes[0].set_ylim(13, 18)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(path or FIG / 'anytime.pdf')
    fig.savefig(FIG / 'anytime.png', dpi=200)
    plt.close(fig)


def fig_params(path=None):
    plt = _plt()
    rows = read('params_runs.csv')
    pc = per_case(rows)
    agg = defaultdict(list)
    for (lay, reg, m, p), v in pc.items():
        agg[(m, p)].append(v)
    fig, ax = plt.subplots(figsize=(3.5, 1.6))
    xs, labels = [], []
    pos = 0
    for fam in ('GA', 'ACO'):
        for var in ('F', 'A', 'BA'):
            m = f'{fam}-{var}'
            vals = sorted((mean(v), p) for (mm, p), v in agg.items() if mm == m)
            ys = [v for v, _ in vals]
            ls, mk = STYLE[var]
            ax.plot([pos] * len(ys), ys, ls='none', marker=mk, ms=4.5, color=COLORS[var],
                    markeredgecolor='white', markeredgewidth=0.6)
            ax.plot([pos - .18, pos + .18], [min(ys)] * 2, color=COLORS[var], lw=1)
            ax.plot([pos - .18, pos + .18], [max(ys)] * 2, color=COLORS[var], lw=1)
            ax.plot([pos, pos], [min(ys), max(ys)], color=COLORS[var], lw=1)
            if m == 'ACO-F':
                groups = defaultdict(list)
                for v, p in vals:
                    groups[p.split('rho=')[1].split(',')[0]].append(v)
                for rho, vs in groups.items():
                    ax.annotate(f'$\\rho$={rho}', (pos, mean(vs)), xytext=(6, -3), textcoords='offset points',
                                fontsize=6, color='#444444')
            xs.append(pos)
            labels.append(m)
            pos += 1
        pos += 0.6
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel('Certified gap (%)')
    fig.tight_layout(pad=0.4)
    fig.savefig(path or FIG / 'params.pdf')
    fig.savefig(FIG / 'params.png', dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ paper numbers
def checkpoint_rows(name, at):
    """Rows whose gap is the incumbent after `at` evaluations (from traces)."""
    rows = read(f'{name}_runs.csv')
    traces = {t['key']: t['trace'] for t in json.loads((RES / f'{name}_traces.json').read_text())}
    out = []
    for r in rows:
        tr = traces[f"{r['layout']}|{r['regime']}|{r['method']}|{r['seed']}|{r['params']}"]
        v = [val for k, val in tr if k <= at]
        if v:
            out.append({**r, 'gap_pct': 100 * (v[-1] - int(r['lb'])) / v[-1]})
    return out


def fmt(x, d=2):
    s = f'{x:.{d}f}'
    if s.startswith('-'):
        s = '$-$' + s[1:] if float(s) != 0 else s[1:]
    return s


def build(verbose=False):
    FIG.mkdir(parents=True, exist_ok=True)
    M = {}
    say = print if verbose else (lambda *a, **k: None)
    # E5 bounds
    b = read('bounds.csv')
    main_b = [r for r in b if not r['layout'].startswith('S')]
    lift = lambda r: 100 * (int(r['lb']) - int(r['lb_nowindow'])) / int(r['lb_nowindow'])
    M['BoundMaxSec'] = fmt(max(float(r['seconds']) for r in b), 2)
    M['MainCases'] = str(len(main_b))
    for reg, key in (('mixed', 'Mixed'), ('power-limited', 'Power'), ('crew-limited', 'Crew'), ('headroom', 'Head')):
        v = [lift(r) for r in main_b if r['regime'] == reg]
        M[f'WinLift{key}'] = fmt(mean(v))
        M[f'WinLift{key}Max'] = fmt(max(v))
    M['WinLiftCharger'] = fmt(mean(lift(r) for r in main_b if r['regime'] in ('mixed', 'power-limited')))
    say('E5 window lift by regime:', {k: v for k, v in M.items() if k.startswith('WinLift')})
    # E1 main
    rows = read('main_runs.csv')
    pc = per_case(rows)
    nmap = {r['layout']: r['n'] for r in rows}
    by = defaultdict(lambda: defaultdict(list))
    for (l, reg, m, p), v in pc.items():
        by[m][size_class(nmap[l])].append(v)
        by[m]['all'].append(v)
    wall = defaultdict(list)
    for r in rows:
        if size_class(r['n']) == '128':
            wall[r['method']].append(float(r['wall_s']))
    lines = []
    say('\nE1 mean certified gap (%) by size class')
    for m in ORDER:
        vals = [mean(by[m][k]) for k in ('real', '32', '64', '128', 'all')]
        say(f'{m:7s}', ' '.join(f'{v:6.2f}' for v in vals), f'| {mean(wall[m]):.2f}s @128')
        best = {k: min(mean(by[mm][k]) for mm in ORDER) for k in ('real', '32', '64', '128', 'all')}
        cells = [(r'\textbf{%s}' if abs(v - best[k]) < 5e-3 else '%s') % fmt(v)
                 for v, k in zip(vals, ('real', '32', '64', '128', 'all'))]
        lines.append(f"{m} & " + ' & '.join(cells) + f" & {fmt(mean(wall[m]), 1)} \\\\")
    (ROOT / 'paper' / 'tab-main.tex').write_text('\n'.join(lines) + '\n')
    for m in ORDER:
        M[m.replace('-', '').replace('GA', 'Ga').replace('ACO', 'Aco').replace('BA', 'Ba').replace('AOS', 'Aos')
          .replace('Greedy', 'Greedy').replace('ILS', 'Ils') + 'Gap'] = fmt(mean(by[m]['all']))
    M['BestBioAll'] = fmt(min(mean(by[m]['all']) for m in ORDER[2:]))
    M['WorstBioAll'] = fmt(max(mean(by[m]['all']) for m in ORDER[2:]))

    def P(tag, a, b, src=rows, filt=None):
        r = paired(src, a, b, filt=filt)
        M[tag] = fmt(r['mean'])
        M[tag + 'Lo'] = fmt(r['lo'])
        M[tag + 'Hi'] = fmt(r['hi'])
        M[tag + 'Wins'] = str(r['wins'])
        M[tag + 'N'] = str(r['n'])
        say(f'{tag:14s} {a} vs {b}: {r["mean"]:+.3f} [{r["lo"]:+.3f}, {r["hi"]:+.3f}] wins {r["wins"]}/{r["n"]}')
    big = lambda l, reg: l.startswith('G128')
    say('\nE1 paired differences in certified gap (pp; positive = first method better)')
    P('AcoBaF', 'ACO-BA', 'ACO-F'); P('AcoBaFBig', 'ACO-BA', 'ACO-F', filt=big)
    P('AcoAF', 'ACO-A', 'ACO-F'); P('AcoAFBig', 'ACO-A', 'ACO-F', filt=big)
    P('AcoBaA', 'ACO-BA', 'ACO-A')
    P('GaAF', 'GA-A', 'GA-F'); P('GaBaF', 'GA-BA', 'GA-F'); P('GaBaA', 'GA-BA', 'GA-A'); P('GaBaAos', 'GA-BA', 'GA-AOS')
    P('GaBaIls', 'GA-BA', 'ILS'); P('AcoBaIls', 'ACO-BA', 'ILS'); P('GaFIls', 'GA-F', 'ILS')
    P('GaBaAcoBa', 'GA-BA', 'ACO-BA')
    cp = checkpoint_rows('main', 1000)
    say('\nE1 at 1,000 evaluations')
    P('GaAFk', 'GA-A', 'GA-F', src=cp); P('GaBaFk', 'GA-BA', 'GA-F', src=cp); P('GaAosFk', 'GA-AOS', 'GA-F', src=cp)
    P('GaAFkBig', 'GA-A', 'GA-F', src=cp, filt=big)
    P('AcoBaFk', 'ACO-BA', 'ACO-F', src=cp)
    # mean makespan improvement in seconds at 128
    ms = per_case(rows, 'makespan')
    d = [ms[(l, reg, 'ACO-F', 'default')] - ms[(l, reg, 'ACO-BA', 'default')] for (l, reg, m, p) in ms
         if m == 'ACO-BA' and l.startswith('G128')]
    M['AcoBaFBigSec'] = fmt(mean(d), 0)
    # E2 parameters
    try:
        pr = read('params_runs.csv')
        ppc = per_case(pr)
        agg = defaultdict(list)
        for (l, reg, m, p), v in ppc.items():
            agg[(m, p)].append(v)
        say('\nE2 mean gap per setting')
        for m in ('GA-F', 'GA-A', 'GA-BA', 'ACO-F', 'ACO-A', 'ACO-BA'):
            vals = {p: mean(v) for (mm, p), v in agg.items() if mm == m}
            say(f'{m:7s}', {p: round(v, 2) for p, v in sorted(vals.items())})
            key = m.replace('-', '').replace('GA', 'Ga').replace('ACO', 'Aco').replace('BA', 'Ba')
            M[key + 'Spread'] = fmt(max(vals.values()) - min(vals.values()))
            M[key + 'Worst'] = fmt(max(vals.values()))
            M[key + 'Best'] = fmt(min(vals.values()))
        fig_params()
    except FileNotFoundError:
        say('E2 not available yet')
    # E3 ablation
    try:
        ab = read('ablation_runs.csv') + [r for r in rows if r['method'] in ('ACO-A', 'ACO-BA', 'ACO-F')]
        say('\nE3 ACO-BA ablation (vs ACO-A)')
        P('AblOps', 'ACO-BA-ops', 'ACO-A', src=ab); P('AblCut', 'ACO-BA-cut', 'ACO-A', src=ab)
        P('AblCutBig', 'ACO-BA-cut', 'ACO-A', src=ab, filt=big); P('AblOpsBig', 'ACO-BA-ops', 'ACO-A', src=ab, filt=big)
        if any(r['method'] == 'ACO-AOS' for r in ab):
            P('AblAos', 'ACO-AOS', 'ACO-A', src=ab); P('AblAosBig', 'ACO-AOS', 'ACO-A', src=ab, filt=big)
            P('AblOpsAos', 'ACO-BA-ops', 'ACO-AOS', src=ab); P('AblOpsAosBig', 'ACO-BA-ops', 'ACO-AOS', src=ab, filt=big)
        # share of ACO evaluations spent in local search vs GA mutation share (structural explanation)
        M['AcoLsShare'] = fmt(100 * 64 / (20 + 64), 0)
    except FileNotFoundError:
        say('E3 not available yet')
    # E4 small exact
    try:
        ex = {(r['layout'], r['regime']): r for r in read('exact_optima.csv')}
        sm = read('small_runs.csv')
        M['SmallCases'] = str(len(ex))
        M['SmallProved'] = str(sum(r['status'] == 'OPTIMAL' for r in ex.values()))
        M['SmallCpMax'] = fmt(max(float(r['seconds']) for r in ex.values()), 1)
        slack = [100 * (int(r['optimum']) - int(r['lb'])) / int(r['optimum']) for r in ex.values() if r['status'] == 'OPTIMAL']
        M['SmallLbSlack'] = fmt(mean(slack)); M['SmallLbSlackMax'] = fmt(max(slack)); M['SmallLbSlackMin'] = fmt(min(slack))
        lines = []
        say('\nE4 small cases: hit rate, mean gap to optimum, mean certified gap')
        tg = []
        for m in ORDER:
            rr = [r for r in sm if r['method'] == m and ex[(r['layout'], r['regime'])]['status'] == 'OPTIMAL']
            gaps = [100 * (int(r['makespan']) - int(ex[(r['layout'], r['regime'])]['optimum'])) / int(r['makespan']) for r in rr]
            hit = 100 * sum(g < 1e-9 for g in gaps) / len(gaps)
            tg.append((m, hit, mean(gaps), mean(float(r['gap_pct']) for r in rr)))
            say(f'{m:7s} hit {hit:6.1f}%  gap-to-opt {mean(gaps):.3f}%  certified {mean(float(r["gap_pct"]) for r in rr):.2f}%')
        M['SmallBestGap'] = fmt(max(g for m, h, g, c in tg if m not in ('Greedy', 'ILS')), 2)
        M['SmallIlsGap'] = fmt([g for m, h, g, c in tg if m == 'ILS'][0])
        M['SmallGreedyGap'] = fmt([g for m, h, g, c in tg if m == 'Greedy'][0])
        best_hit = max(h for m, h, g, c in tg)
        (ROOT / 'paper' / 'tab-small.tex').write_text('\n'.join(
            f"{m} & {(r'\textbf{%s}' if abs(h-best_hit)<1e-9 else '%s') % fmt(h,1)} & {fmt(g,2)} \\\\" for m, h, g, c in tg) + '\n')
        M['SmallGaHit'] = fmt(min(h for m, h, g, c in tg if m.startswith(('GA', 'ACO'))), 1)
        M['SmallBioHitMax'] = fmt(max(h for m, h, g, c in tg if m.startswith(('GA', 'ACO'))), 1)
        M['SmallIlsHit'] = fmt([h for m, h, g, c in tg if m == 'ILS'][0], 1)
        hit = {m: h for m, h, g, c in tg}
        M['SmallGaFHit'] = fmt(hit['GA-F'], 0)
        M['SmallGaAHit'] = fmt(min(hit[m] for m in ('GA-A', 'GA-AOS', 'GA-BA')), 0)
        M['SmallGaAdaptMin'] = fmt(max(hit[m] for m in ('GA-A', 'GA-AOS', 'GA-BA')), 0)
    except FileNotFoundError:
        say('E4 not available yet')
    # E6 upgrade
    try:
        up = read('upgrade.csv')
        say('\nE6 upgrade')
        lines = []
        for lid in sorted({r['layout'] for r in up}, key=lambda s: (len(s), s)):
            rr = {r['design']: r for r in up if r['layout'] == lid}
            base = int(rr['base']['ub'])
            cells = []
            for dsg in ('base', '+drone', '+pack', '+charger', '+worker', '+pack+charger'):
                u, l = int(rr[dsg]['ub']), int(rr[dsg]['lb'])
                cells.append(f'{u/60:.0f}/{l/60:.0f}')
            say(lid, cells)
            lines.append(f"{lid} & " + ' & '.join(cells) + ' \\\\')
        (ROOT / 'paper' / 'tab-upgrade.tex').write_text('\n'.join(lines) + '\n')
    except FileNotFoundError:
        say('E6 not available yet')
    fig_anytime()
    (ROOT / 'paper' / 'results-macros.tex').write_text(
        ''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in sorted(M.items())))
    return M


if __name__ == '__main__':
    build(verbose=True)
