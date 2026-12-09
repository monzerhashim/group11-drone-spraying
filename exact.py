"""Small exact route-selection and ground-scheduling MILP (SciPy/HiGHS)."""

from dataclasses import dataclass
from itertools import combinations, permutations
from time import perf_counter
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array

from spray_core import Charge, Schedule, Sortie, dispatch, route, validate


def complete_routes(instance):
    """Enumerate every feasible block subset, keeping a dominant ordering.

    In this point-block model all route-dependent times/energy for a fixed
    subset are nondecreasing in flight distance. Thus a shortest feasible
    ordering dominates all other orderings for that subset.
    """
    if len(instance.blocks) > 9:
        raise ValueError('Use complete route enumeration only on small cases')
    pool = []
    indices = range(len(instance.blocks))
    for size in range(1, len(instance.blocks) + 1):
        for subset in combinations(indices, size):
            if sum(instance.blocks[i].liquid for i in subset) > instance.tank + 1e-9:
                continue
            choices = (route(instance, order) for order in permutations(subset))
            chosen = min((r for r in choices if r is not None),
                         key=lambda r: (r.flight, r.recharge, r.energy, r.blocks), default=None)
            if chosen is not None:
                pool.append(chosen)
    return tuple(pool)


def expr(*terms):
    result = {}
    for factor, term in terms:
        for k, coef in (term.items() if isinstance(term, dict) else [(term, 1)]):
            result[k] = result.get(k, 0) + factor * coef
    return {k: v for k, v in result.items() if v != 0}


class LinearModel:
    def __init__(self):
        self.cost, self.upper, self.integer, self.rows = [], [], [], []

    def var(self, upper, *, binary=False, cost=0):
        idx = len(self.cost)
        self.cost.append(cost)
        self.upper.append(upper)
        self.integer.append(int(binary))
        return idx

    def row(self, coefficients, low=-np.inf, high=np.inf):
        self.rows.append((coefficients, low, high))

    def solve(self, limit):
        row, col, value, lo, hi = [], [], [], [], []
        for i, (coefs, l, u) in enumerate(self.rows):
            for k, v in coefs.items():
                row.append(i)
                col.append(k)
                value.append(v)
            lo.append(l)
            hi.append(u)
        a = coo_array((value, (row, col)), shape=(len(lo), len(self.cost))).tocsc()
        with warnings.catch_warnings():
            # SciPy passes unknown options directly to the underlying HiGHS solver.
            warnings.filterwarnings('ignore', message='Unrecognized options detected:.*threads')
            return milp(self.cost, integrality=self.integer, bounds=Bounds(0, self.upper),
                        constraints=LinearConstraint(a, lo, hi),
                        options={'time_limit': limit, 'mip_rel_gap': 0.0, 'threads': 1})


@dataclass(frozen=True)
class ExactResult:
    schedule: Schedule | None
    lower_bound: float | None
    status: str
    seconds: float


def solve_exact(instance, *, fixed=None, seconds=30, known_upper=None):
    """Solve over all feasible subsets, or over a supplied exact-cover set.

    Packs are identical and initially ready: each source-to-sink chain is one
    physical pack. This avoids assigning explicit interchangeable pack labels.
    Supply known_upper only when it comes from a validated schedule *for this
    exact model and route set*.
    """
    started = perf_counter()
    n = len(instance.blocks)
    joint = fixed is None
    if joint:
        pool = complete_routes(instance)
        choices = [pool] * n
        seed = dispatch(instance, tuple(route(instance, (i,)) for i in range(n)))
    else:
        fixed = tuple(fixed)
        choices = [(r,) for r in fixed]
        seed = dispatch(instance, fixed)
    horizon = validate(instance, seed)
    if known_upper is not None:
        horizon = min(horizon, known_upper)
    h = int(horizon)
    sj = range(len(choices))
    m = LinearModel()
    binary = lambda: m.var(1, binary=True)
    T = m.var(h, cost=1)
    z = [[binary() for _ in options] for options in choices]
    select = [{v: 1 for v in group} for group in z]
    y, used, first = ([binary() for _ in sj] for _ in range(3))
    a, u, s, g = ([m.var(h) for _ in sj] for _ in range(4))
    edges = {(i, j): binary() for i in sj for j in sj if i != j and (not joint or i < j)}
    drone = [[binary() for _ in range(instance.drones)] for _ in sj]
    charger = [[binary() for _ in range(instance.chargers)] for _ in sj]
    prep_staff = [[binary() for _ in range(instance.workers)] for _ in sj]
    post_staff = [[binary() for _ in range(instance.workers)] for _ in sj]
    coeff = lambda j, field: {v: getattr(r, field) for v, r in zip(z[j], choices[j])}
    lift = [expr((1, a[j]), (1, coeff(j, 'prep'))) for j in sj]
    land = [expr((1, lift[j]), (1, coeff(j, 'flight'))) for j in sj]
    finish = [expr((1, u[j]), (1, coeff(j, 'removal'))) for j in sj]

    for j in sj:
        m.row(expr((1, select[j]), (-1, y[j])), 0, 0)
        if not joint:
            m.row({y[j]: 1}, 1, 1)
        for variables, active in [(drone[j], y[j]), (charger[j], used[j]),
                                  (prep_staff[j], y[j]), (post_staff[j], y[j])]:
            m.row(expr((1, {v: 1 for v in variables}), (-1, active)), 0, 0)
        for time, active in [(a[j], y[j]), (u[j], y[j]), (s[j], used[j]), (g[j], used[j])]:
            m.row({time: 1, active: -h}, high=0)
        m.row(expr((1, land[j]), (-1, u[j])), high=0)
        m.row(expr((1, finish[j]), (-1, T)), high=0)
        m.row(expr((1, finish[j]), (1, coeff(j, 'cooling')), (-1, s[j]),
                   (h + max(r.cooling for r in choices[j]), used[j])),
              high=h + max(r.cooling for r in choices[j]))
        q = coeff(j, 'recharge')
        big = max(h, max(q.values()))
        m.row(expr((1, g[j]), (-1, s[j]), (-1, q), (big, used[j])), high=big)
        m.row(expr((-1, g[j]), (1, s[j]), (1, q), (big, used[j])), high=big)
        m.row(expr((1, first[j]), (1, {v: 1 for (orig, dest), v in edges.items() if dest == j}),
                   (-1, y[j])), 0, 0)
        m.row(expr((1, {v: 1 for (orig, dest), v in edges.items() if orig == j}),
                   (-1, used[j])), 0, 0)
        m.row({used[j]: 1, y[j]: -1}, high=0)
    for (i, j), v in edges.items():
        m.row({g[i]: 1, a[j]: -1, v: h}, high=h)
    m.row({b: 1 for b in first}, high=instance.packs)
    for i in range(n):
        m.row({v: 1 for j in sj for v, r in zip(z[j], choices[j]) if i in r.blocks}, 1, 1)
    if joint:
        m.row({a[0]: 1}, 0, 0)
        for j in range(len(choices) - 1):
            m.row({y[j]: -1, y[j + 1]: 1}, high=0)
            m.row({a[j]: 1, a[j + 1]: -1, y[j + 1]: h}, high=h)

    def disjoint(jobs):
        for (i, p, e, x), (j, p1, e1, x1) in combinations(jobs, 2):
            if i == j:  # prep and post of the same sortie are already ordered
                continue
            for b, b1 in zip(x, x1):
                order = binary()
                m.row(expr((1, e), (-1, p1), (h, b), (h, b1), (h, order)), high=3*h)
                m.row(expr((1, e1), (-1, p), (h, b), (h, b1), (-h, order)), high=2*h)

    disjoint([(j, a[j], finish[j], drone[j]) for j in sj])
    disjoint([(j, s[j], g[j], charger[j]) for j in sj])
    disjoint([(j, a[j], lift[j], prep_staff[j]) for j in sj]
             + [(j, u[j], finish[j], post_staff[j]) for j in sj])
    for resources, fields in [(instance.drones, ('prep', 'flight', 'removal')),
                              (instance.workers, ('prep', 'removal'))]:
        m.row(expr((-resources, T), *((1, coeff(j, field)) for j in sj for field in fields)), high=0)
    m.row(expr((-instance.chargers, T), *((1, g[j]) for j in sj), *((-1, s[j]) for j in sj)), high=0)

    result = m.solve(seconds)
    dual = getattr(result, 'mip_dual_bound', None)
    elapsed = perf_counter() - started
    if result.x is None:
        if result.status == 1 and seed.makespan <= h:
            return ExactResult(seed, dual, 'limit (dispatch incumbent)', elapsed)
        return ExactResult(None, dual, f'solver status {result.status}', elapsed)
    v = result.x
    active = [j for j in sj if v[y[j]] > .5]
    successor = {i: j for (i, j), p in edges.items() if v[p] > .5}
    pack = {}
    for b, root in enumerate(j for j in active if v[first[j]] > .5):
        while root is not None:
            if root in pack:
                raise AssertionError('Invalid pack path in MILP output')
            pack[root] = b
            root = successor.get(root)
    assert len(pack) == len(active)
    index = lambda variables: next(i for i, p in enumerate(variables) if v[p] > .5)
    tick = lambda variable: round(v[variable])
    sorties, uses = [], []
    for item, j in enumerate(active):
        r = choices[j][index(z[j])]
        t0, t1 = tick(a[j]), tick(u[j])
        sorties.append(Sortie(r, index(drone[j]), pack[j], index(prep_staff[j]), t0, t0+r.prep,
                              t0+r.prep+r.flight, index(post_staff[j]), t1, t1+r.removal))
        if j in successor:
            uses.append(Charge(item, index(charger[j]), tick(s[j]), tick(g[j])))
    schedule = Schedule(tuple(sorties), tuple(uses))
    actual = validate(instance, schedule)
    if result.status == 0 and abs(actual - result.fun) >= 1e-5:
        raise AssertionError('Validated makespan does not match the optimal objective')
    return ExactResult(schedule, dual, 'optimal' if result.status == 0 else 'limit (MILP incumbent)', elapsed)
