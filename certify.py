"""Instance-level lower bound, certificate check and bottleneck profile.

Wraps the route-independent radial/terminal workload LP (global_bound.py).
The bound is valid for every feasible schedule of the full-rate model, so
100*(UB-LB)/UB is a certified optimality gap for any heuristic schedule.
"""
from functools import lru_cache

from global_bound import DUAL, Workload


def certify(ins, *, window=True):
    w = Workload(ins)
    slots = min(ins.chargers, ins.packs)
    prog = w.build(ins.packs, slots, ins.workers, charge_window=window)
    lb, cert, msg = prog.optimize()
    if cert is None:
        return dict(lb=0, profile=None, window_s=0, slots=slots, ok=False)
    u, v = cert
    # independent integer replay of the dual certificate
    checked = prog.certificate(u, v)
    lb_checked = max(0, -(-checked // DUAL))
    assert lb_checked == lb
    # the five appended rows are crew, drone, pack, charger, terminal-count
    m = len(prog.rhs)
    crew, drone, pack, charger = (abs(u[m - 5]), abs(u[m - 4]), abs(u[m - 3]), abs(u[m - 2]))
    cap = (ins.drones, ins.workers, slots, ins.packs)
    shares = [drone * cap[0], crew * cap[1], charger * cap[2], pack * cap[3]]
    tot = sum(shares)
    profile = [s / tot for s in shares] + [0.0] if tot else None
    offset = 2 * w.min_duty + ins.cooling if w.tail_counts[0] > ins.packs else 0
    return dict(lb=lb, profile=profile, window_s=offset if window else 0, slots=slots, ok=True,
                min_sorties=w.tail_counts[0])
