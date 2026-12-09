"""Bio-inspired search for joint sortie routing and depot scheduling.

All methods share one encoding (a block permutation plus optional sortie
separators), one decoder (greedy split + resource-feasible dispatch) and one
evaluation budget. Variants differ only in how they adapt.

GA-F    fixed crossover/mutation rates, uniform mutation-operator choice
GA-A    Srinivas-Patnaik adaptive crossover/mutation rates
GA-AOS  GA-A + credit-based adaptive operator selection (probability matching)
GA-BA   GA-A + bottleneck-aware operator selection guided by the
        route-independent lower-bound certificate (proposed)
ACO-F   MAX-MIN ant system, fixed evaporation, uniform local-search operators
ACO-A   adaptive evaporation and exploitation driven by stagnation
ACO-BA  ACO-A + bottleneck-aware cut heuristic and local-search operators (proposed)
Greedy  nearest-neighbour tour, greedy split
ILS     iterated local search with the same operators (non-bio baseline)
"""
from dataclasses import dataclass, field
from math import exp, hypot
from random import Random
from time import perf_counter

from spray_core import dispatch, split, validate

OPS = ('swap', 'two_opt', 'merge', 'split', 'relocate', 'reorder')
RES = ('drone', 'crew', 'charger', 'pack', 'sched')
# Expected effect of each move on each pressure (rows: OPS, cols: RES).
AFFINITY = {
    'swap':     (0.4, 0.1, 0.1, 0.2, 0.5),
    'two_opt':  (1.0, 0.0, 0.5, 0.6, 0.1),
    'merge':    (0.1, 1.0, 0.9, 0.6, 0.0),
    'split':    (0.6, 0.0, 0.0, 0.1, 0.8),
    'relocate': (0.5, 0.3, 0.4, 0.5, 0.4),
    'reorder':  (0.0, 0.3, 0.6, 0.6, 1.0),
}


class Budget(Exception):
    pass


@dataclass
class Evaluator:
    """Counts unique decoder calls and records the anytime trajectory."""
    ins: object
    limit: int
    lb: int = 0
    calls: int = 0
    requests: int = 0
    request_cap: int = 0   # 0 = no cap (main studies); small cases use 25x the budget
    best: int = 10**12
    best_sol: tuple = None
    trace: list = field(default_factory=list)
    cache: dict = field(default_factory=dict)

    def __call__(self, order, cuts):
        key = (order, cuts)
        self.requests += 1
        if self.request_cap and self.requests > self.request_cap * self.limit:  # converged: almost every candidate is a duplicate
            raise Budget
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        if self.calls >= self.limit:
            raise Budget
        self.calls += 1
        routes = split(self.ins, order, cuts)
        value = dispatch(self.ins, routes).makespan
        self.cache[key] = (value, routes)
        if value < self.best:
            self.best, self.best_sol = value, (order, cuts)
            self.trace.append((self.calls, value))
            if value <= self.lb:  # certified optimal: stop early
                raise Budget
        return value, routes


# ---------------------------------------------------------------- pressures
def route_pressure(ins, routes, makespan, slots, window):
    """Route-level workload bounds divided by the achieved makespan."""
    occ = [r.prep + r.flight + r.removal for r in routes]
    crew = [r.prep + r.removal for r in routes]
    k = len(routes)
    extra = max(0, k - ins.packs)  # at least this many recharges
    recharges = sorted(r.recharge for r in routes)[:extra]
    drone = sum(occ) / ins.drones
    worker = sum(crew) / ins.workers
    charger = (sum(recharges) / slots + (window if extra else 0))
    pack = (sum(occ) + extra * ins.cooling + sum(recharges)) / ins.packs
    p = [drone / makespan, worker / makespan, charger / makespan, pack / makespan]
    return p + [max(0.0, 1.0 - max(p))]


def op_scores(profile):
    return {op: sum(a * b for a, b in zip(AFFINITY[op], profile)) for op in OPS}


# ---------------------------------------------------------------- operators
def boundaries(ins, order, cuts, routes):
    """Start positions of each sortie in the permutation."""
    starts, pos = [], 0
    for r in routes:
        starts.append(pos)
        pos += len(r.blocks)
    return starts


def apply(op, ins, order, cuts, routes, rng):
    n = len(order)
    order = list(order)
    cuts = set(cuts)
    if n < 3:
        op = 'swap'
    if op == 'swap':
        i, j = rng.sample(range(n), 2)
        order[i], order[j] = order[j], order[i]
    elif op == 'two_opt':
        i, j = sorted(rng.sample(range(n), 2))
        order[i:j + 1] = reversed(order[i:j + 1])
    elif op == 'merge':
        if cuts:
            cuts.discard(rng.choice(sorted(cuts)))
        else:  # move a block from the smallest sortie into a neighbour position
            small = min(routes, key=lambda r: len(r.blocks))
            b = rng.choice(small.blocks)
            order.remove(b)
            order.insert(rng.randrange(n), b)
    elif op == 'split':
        long = max(routes, key=lambda r: r.prep + r.flight)
        starts = boundaries(ins, order, cuts, routes)
        idx = routes.index(long)
        s, e = starts[idx], starts[idx] + len(long.blocks)
        if e - s >= 2:
            cuts.add(rng.randrange(s + 1, e))
        else:
            cuts.add(rng.randrange(1, n))
    elif op == 'relocate':
        i = rng.randrange(n)
        b = order.pop(i)
        order.insert(rng.randrange(n), b)
        cuts = {c for c in cuts if c != i}
    elif op == 'reorder':
        starts = boundaries(ins, order, cuts, routes)
        if len(starts) >= 2:
            k = rng.randrange(len(starts))
            s = starts[k]
            e = starts[k + 1] if k + 1 < len(starts) else n
            seg = order[s:e]
            rest = order[:s] + order[e:]
            # insert the whole sortie before another sortie start
            other = [p if p < s else p - (e - s) for p in starts if p != s]
            at = rng.choice(other + [len(rest)])
            order = rest[:at] + seg + rest[at:]
            shift = {c for c in cuts if not s <= c < e}
            cuts = {c for c in shift}
            cuts.update({at, at + len(seg)})
            cuts = {c for c in cuts if 0 < c < n}
    return tuple(order), frozenset(c for c in cuts if 0 < c < n)


def ox(a, b, rng):
    n = len(a)
    i, j = sorted(rng.sample(range(n + 1), 2))
    kept = a[i:j]
    s = set(kept)
    rest = [x for x in b if x not in s]
    return tuple(rest[:i] + list(kept) + rest[i:])


# ---------------------------------------------------------------- policies
class Policy:
    """Chooses a mutation/local-search operator."""

    def __init__(self, kind, rng, global_profile=None):
        self.kind, self.rng = kind, rng
        self.q = {op: 1.0 for op in OPS}       # credit estimates
        self.global_profile = global_profile  # dual shares from the LP certificate
        self.local = [0.25, 0.25, 0.25, 0.25, 0.0]
        self.pmin = 0.04
        self.uses = {op: 0 for op in OPS}

    def probabilities(self):
        if self.kind == 'uniform':
            return {op: 1 / len(OPS) for op in OPS}
        credit = self._norm(self.q)
        if self.kind == 'aos':
            return self._floor(credit)
        prof = list(self.local)
        if self.global_profile is not None:
            prof = [0.5 * a + 0.5 * b for a, b in zip(prof, self.global_profile)]
        s = op_scores(prof)
        bott = self._norm({k: v * v for k, v in s.items()})
        return self._floor({op: 0.6 * bott[op] + 0.4 * credit[op] for op in OPS})

    def _norm(self, d):
        t = sum(d.values()) or 1.0
        return {k: v / t for k, v in d.items()}

    def _floor(self, p):
        k = len(p)
        return {op: self.pmin + (1 - k * self.pmin) * v for op, v in p.items()}

    def choose(self):
        p = self.probabilities()
        op = self.rng.choices(OPS, weights=[p[o] for o in OPS], k=1)[0]
        self.uses[op] += 1
        return op

    def reward(self, op, parent, child):
        gain = max(0.0, (parent - child) / parent)
        self.q[op] = 0.8 * self.q[op] + 0.2 * (gain * 50 + 0.02)

    def observe(self, pressure):
        tot = sum(pressure[:4]) or 1.0
        self.local = [x / tot for x in pressure[:4]] + [pressure[4]]


# ---------------------------------------------------------------- GA
def ga(ev, rng, *, variant, pop=40, pc=0.9, pm=0.3, profile=None, slots=1, window=0, init=()):
    ins = ev.ins
    n = len(ins.blocks)
    kind = {'GA-F': 'uniform', 'GA-A': 'uniform', 'GA-AOS': 'aos', 'GA-BA': 'bottleneck',
            'GA-BA-nodual': 'bottleneck'}[variant]
    if variant.endswith('nodual'):
        profile = None
    adaptive = variant != 'GA-F'
    policy = Policy(kind, rng, profile)
    seeds = [nearest_tour(ins)]
    P = []
    for i in range(pop):
        order = seeds[0] if i == 0 else tuple(rng.sample(range(n), n))
        cuts = frozenset() if i == 0 else frozenset(c for c in range(1, n) if rng.random() < 0.05)
        if 1 <= i <= len(init):  # warm start (used only by the depot-upgrade study)
            order, cuts = init[i - 1]
        v, r = ev(order, cuts)
        P.append((v, order, cuts, r))
    gen = 0
    while True:
        gen += 1
        P.sort(key=lambda t: t[0])
        fmin, fmax = P[0][0], P[-1][0]
        favg = sum(t[0] for t in P) / len(P)
        if kind == 'bottleneck' and gen % 5 == 1:
            policy.observe(route_pressure(ins, P[0][3], P[0][0], slots, window))
        children = [P[0], P[1]]  # elitism
        while len(children) < pop:
            a = min(rng.sample(P, 3), key=lambda t: t[0])
            b = min(rng.sample(P, 3), key=lambda t: t[0])
            better = min(a[0], b[0])
            if adaptive:  # Srinivas & Patnaik (1994), minimisation form
                span = max(1e-9, favg - fmin)
                pcx = 1.0 if better > favg else max(0.5, (better - fmin) / span)
            else:
                pcx = pc
            if rng.random() < pcx:
                order = ox(a[1], b[1], rng)
                cuts = frozenset(c for c in range(1, n)
                                 if c in (a[2] if rng.random() < 0.5 else b[2]))
            else:
                order, cuts = a[1], a[2]
            v, r = ev(order, cuts)
            if adaptive:
                span = max(1e-9, favg - fmin)
                pmx = 0.5 if v > favg else max(0.05, 0.5 * (v - fmin) / span)
            else:
                pmx = pm
            if rng.random() < pmx:
                op = policy.choose()
                o2, c2 = apply(op, ins, order, cuts, r, rng)
                v2, r2 = ev(o2, c2)
                policy.reward(op, v, v2)
                order, cuts, v, r = o2, c2, v2, r2
            children.append((v, order, cuts, r))
        P = children


# ---------------------------------------------------------------- ACO
def aco(ev, rng, *, variant, ants=20, rho=0.1, alpha=1.0, beta=2.0, ls_moves=None,
        profile=None, slots=1, window=0):
    ins = ev.ins
    n = len(ins.blocks)
    pts = [(b.x, b.y) for b in ins.blocks]
    dep = ins.depot
    d = [[hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]) + 1.0 for j in range(n)] for i in range(n)]
    d0 = [hypot(p[0] - dep[0], p[1] - dep[1]) + 1.0 for p in pts]
    eta = [[(1.0 / x) ** beta for x in row] for row in d]
    eta0 = [(1.0 / x) ** beta for x in d0]
    tau = [[1.0] * n for _ in range(n + 1)]  # row n = from depot
    tcut = [[1.0, 1.0] for _ in range(n)]    # [no cut, cut] after block i
    tmax, tmin = 5.0, 0.05
    kind = {'ACO-F': 'uniform', 'ACO-A': 'uniform', 'ACO-BA': 'bottleneck',
            'ACO-BA-ops': 'bottleneck', 'ACO-BA-cut': 'uniform', 'ACO-AOS': 'aos',
            'ACO-BA-nodual': 'bottleneck'}[variant]
    if variant.endswith('nodual'):
        profile = None
    adaptive = variant != 'ACO-F'
    steer_cuts = variant in ('ACO-BA', 'ACO-BA-cut', 'ACO-BA-nodual')
    policy = Policy(kind, rng, profile)
    ls_moves = ls_moves if ls_moves is not None else max(10, n // 2)
    stagn, rho_t, q0 = 0, rho, 0.0
    cut_bias = 1.0
    best_it = None
    while True:
        built = []
        for _ in range(ants):
            left = set(range(n))
            order, cuts, prev = [], set(), n
            load = 0.0
            while left:
                cand = list(left)
                if prev == n:
                    w = [tau[n][j] ** alpha * eta0[j] for j in cand]
                else:
                    w = [tau[prev][j] ** alpha * eta[prev][j] for j in cand]
                if adaptive and q0 > 0 and rng.random() < q0:
                    j = cand[max(range(len(cand)), key=w.__getitem__)]
                else:
                    j = rng.choices(cand, weights=w, k=1)[0]
                left.discard(j)
                order.append(j)
                load += ins.blocks[j].liquid
                if left:
                    pc_ = tcut[j][1] * cut_bias / (tcut[j][0] + tcut[j][1] * cut_bias)
                    if rng.random() < pc_ * 0.25:
                        cuts.add(len(order))
                        prev = n
                        continue
                prev = j
            o, c = tuple(order), frozenset(cuts)
            v, r = ev(o, c)
            built.append((v, o, c, r))
        built.sort(key=lambda t: t[0])
        cur = built[0]
        # local search on the iteration best
        for _ in range(ls_moves):
            op = policy.choose()
            o2, c2 = apply(op, ins, cur[1], cur[2], cur[3], rng)
            v2, r2 = ev(o2, c2)
            policy.reward(op, cur[0], v2)
            if v2 <= cur[0]:
                cur = (v2, o2, c2, r2)
        improved = best_it is None or cur[0] < best_it[0]
        if improved:
            best_it, stagn = cur, 0
        else:
            stagn += 1
        if kind == 'bottleneck' or steer_cuts:
            pr = route_pressure(ins, best_it[3], best_it[0], slots, window)
            policy.observe(pr)
        if steer_cuts:
            # fuller sorties when crew/charger/pack dominate; more cuts when drones/sequencing dominate
            cut_bias = exp(1.5 * ((pr[0] + pr[4]) - (pr[1] + pr[2] + pr[3]) / 3))
        if adaptive:
            rho_t = min(0.5, rho * (1 + stagn / 3)) if stagn else rho
            q0 = min(0.7, 0.1 * stagn)
        # evaporate + deposit (global best and iteration best), MMAS bounds
        for row in tau:
            for j in range(n):
                row[j] = max(tmin, row[j] * (1 - rho_t))
        for row in tcut:
            row[0] = max(tmin, row[0] * (1 - rho_t)); row[1] = max(tmin, row[1] * (1 - rho_t))
        for sol, wgt in ((best_it, 1.0), (cur, 0.5)):
            v, o, c, _ = sol
            dep_amt = wgt * (ev.lb / v if ev.lb else 1.0)
            prev = n
            for pos, j in enumerate(o):
                if pos in c:
                    prev = n
                tau[prev][j] = min(tmax, tau[prev][j] + dep_amt)
                prev = j
            for pos, j in enumerate(o[:-1]):
                k = 1 if (pos + 1) in c else 0
                tcut[j][k] = min(tmax, tcut[j][k] + dep_amt)


# ---------------------------------------------------------------- baselines
def nearest_tour(ins):
    n = len(ins.blocks)
    left, cur, out = set(range(n)), ins.depot, []
    while left:
        j = min(left, key=lambda i: (hypot(ins.blocks[i].x - cur[0], ins.blocks[i].y - cur[1]), i))
        out.append(j)
        left.discard(j)
        cur = (ins.blocks[j].x, ins.blocks[j].y)
    return tuple(out)


def ils(ev, rng, *, moves=None, **_):
    ins = ev.ins
    n = len(ins.blocks)
    policy = Policy('uniform', rng)
    o, c = nearest_tour(ins), frozenset()
    v, r = ev(o, c)
    best = (v, o, c, r)
    cur = best
    stall = 0
    while True:
        op = policy.choose()
        o2, c2 = apply(op, ins, cur[1], cur[2], cur[3], rng)
        v2, r2 = ev(o2, c2)
        improved = v2 < cur[0]
        if v2 <= cur[0]:
            cur = (v2, o2, c2, r2)
        stall = 0 if improved else stall + 1
        if cur[0] < best[0]:
            best = cur
        if stall > 4 * n:  # perturb from best
            o3, c3 = best[1], best[2]
            for _ in range(3):
                o3, c3 = apply('relocate', ins, o3, c3, best[3], rng)
            v3, r3 = ev(o3, c3)
            cur, stall = (v3, o3, c3, r3), 0


def greedy(ev, rng, **_):
    o = nearest_tour(ev.ins)
    ev(o, frozenset())
    raise Budget


METHODS = {
    'Greedy': greedy, 'ILS': ils,
    'GA-F': lambda ev, rng, **k: ga(ev, rng, variant='GA-F', **k),
    'GA-A': lambda ev, rng, **k: ga(ev, rng, variant='GA-A', **k),
    'GA-AOS': lambda ev, rng, **k: ga(ev, rng, variant='GA-AOS', **k),
    'GA-BA': lambda ev, rng, **k: ga(ev, rng, variant='GA-BA', **k),
    'ACO-F': lambda ev, rng, **k: aco(ev, rng, variant='ACO-F', **k),
    'ACO-A': lambda ev, rng, **k: aco(ev, rng, variant='ACO-A', **k),
    'ACO-BA': lambda ev, rng, **k: aco(ev, rng, variant='ACO-BA', **k),
    'ACO-BA-ops': lambda ev, rng, **k: aco(ev, rng, variant='ACO-BA-ops', **k),
    'ACO-BA-cut': lambda ev, rng, **k: aco(ev, rng, variant='ACO-BA-cut', **k),
    'ACO-AOS': lambda ev, rng, **k: aco(ev, rng, variant='ACO-AOS', **k),
    'GA-BA-nodual': lambda ev, rng, **k: ga(ev, rng, variant='GA-BA-nodual', **k),
    'ACO-BA-nodual': lambda ev, rng, **k: aco(ev, rng, variant='ACO-BA-nodual', **k),
}


def solve(ins, method, seed, budget, lb=0, profile=None, slots=1, window=0, request_cap=0, init=(), **params):
    """Run one method; return best makespan, validated schedule and trajectory."""
    rng = Random(seed)
    ev = Evaluator(ins, budget, lb, request_cap=request_cap)
    kw = dict(params)
    if method.startswith(('GA', 'ACO')):
        kw.update(profile=profile if '-BA' in method else None, slots=slots, window=window)
    if init:
        kw['init'] = tuple(init)
    t = perf_counter()
    try:
        METHODS[method](ev, rng, **kw)
    except Budget:
        pass
    wall = perf_counter() - t
    o, c = ev.best_sol
    sched = dispatch(ins, split(ins, o, c))
    validate(ins, sched)  # independent feasibility audit
    assert sched.makespan == ev.best
    return dict(makespan=ev.best, evals=ev.calls, requests=ev.requests, wall_s=wall, solution=ev.best_sol,
                schedule=sched, trace=ev.trace,
                sorties=len(sched.sorties), recharges=len(sched.charges))
