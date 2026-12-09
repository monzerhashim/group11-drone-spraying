"""Deterministic sortie construction, depot dispatch, and schedule checking.

Pilot time is in whole seconds; all instance values are synthetic.
"""

from dataclasses import dataclass
from heapq import heappop, heappush
from math import ceil, hypot, isfinite
import json
from urllib.request import urlopen


@dataclass(frozen=True)
class Block:
    name: str
    x: float
    y: float
    liquid: float
    service: int
    energy: float


@dataclass(frozen=True)
class Instance:
    blocks: tuple[Block, ...]
    depot: tuple[float, float]
    drones: int
    packs: int
    chargers: int
    workers: int
    tank: float
    usable_energy: float  # departure energy minus the required landing reserve
    speed: float
    cruise_energy_per_m: float
    flight_overhead: int
    energy_overhead: float
    prep_fixed: int
    refill_rate: float
    removal: int
    cooling: int
    charge_rate: float

    @classmethod
    def from_dict(cls, raw):
        data = dict(raw)
        data['blocks'] = tuple(Block(**b) for b in data['blocks'])
        data['depot'] = tuple(data['depot'])
        obj = cls(**data)
        if not obj.blocks or len({b.name for b in obj.blocks}) != len(obj.blocks):
            raise ValueError('Block IDs must be nonempty as a collection and unique')
        if len(obj.depot) != 2 or not all(map(isfinite, obj.depot)):
            raise ValueError('Depot must contain two finite coordinates')
        for count in (obj.drones, obj.packs, obj.chargers, obj.workers, obj.removal):
            if type(count) is not int or count < 1:
                raise ValueError('Resource counts and removal seconds must be positive integers')
        for seconds in (obj.flight_overhead, obj.prep_fixed, obj.cooling):
            if type(seconds) is not int or seconds < 0:
                raise ValueError('Fixed durations must be nonnegative integers')
        positive = (obj.tank, obj.usable_energy, obj.speed, obj.refill_rate, obj.charge_rate)
        nonnegative = (obj.cruise_energy_per_m, obj.energy_overhead)
        if any(not isfinite(x) or x <= 0 for x in positive):
            raise ValueError('Capacities and rates must be positive and finite')
        if any(not isfinite(x) or x < 0 for x in nonnegative):
            raise ValueError('Flight energy terms must be nonnegative and finite')
        for i, b in enumerate(obj.blocks):
            if (not b.name or type(b.service) is not int or b.service < 1
                    or not all(map(isfinite, (b.x, b.y, b.liquid, b.energy)))
                    or b.liquid <= 0 or b.energy <= 0):
                raise ValueError('Each block needs a name and positive service, liquid and energy')
            if route(obj, (i,)) is None:
                raise ValueError(f'Block {b.name} cannot be served by itself')
        return obj


def fetch_json(url, *, timeout=30):
    """Read a public HTTPS JSON artifact without credentials or drive mounts."""
    if not url.startswith('https://'):
        raise ValueError('Use a public HTTPS dataset URL')
    with urlopen(url, timeout=timeout) as response:
        return json.load(response)


@dataclass(frozen=True)
class Route:
    blocks: tuple[int, ...]
    flight: int
    energy: float
    liquid: float
    prep: int
    removal: int
    cooling: int
    recharge: int


def route(instance, indices):
    """Return a route or None if its tank or landing-reserve budget fails."""
    indices = tuple(indices)
    if (not indices or len(set(indices)) != len(indices)
            or any(type(i) is not int or not 0 <= i < len(instance.blocks) for i in indices)):
        raise ValueError('A sortie needs unique, valid block indices')
    blocks = [instance.blocks[i] for i in indices]
    points = [instance.depot, *((b.x, b.y) for b in blocks), instance.depot]
    distance = sum(hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:]))
    liquid = sum(b.liquid for b in blocks)
    energy = (instance.energy_overhead + distance * instance.cruise_energy_per_m
              + sum(b.energy for b in blocks))
    if liquid > instance.tank + 1e-9 or energy > instance.usable_energy + 1e-9:
        return None
    return Route(indices, instance.flight_overhead + ceil(distance / instance.speed)
                 + sum(b.service for b in blocks), energy, liquid,
                 instance.prep_fixed + ceil(liquid / instance.refill_rate),
                 instance.removal, instance.cooling, ceil(energy / instance.charge_rate))


def split(instance, order, cuts=frozenset()):
    """Build sorties from a permutation and optional position-based separators."""
    if len(order) != len(instance.blocks) or set(order) != set(range(len(instance.blocks))):
        raise ValueError('Order must contain each block exactly once')
    result, current = [], None
    for position, block in enumerate(order):
        candidate = None
        if current is not None and position not in cuts:
            candidate = route(instance, (*current.blocks, block))
        if candidate is None:
            if current is not None:
                result.append(current)
            candidate = route(instance, (block,))
            if candidate is None:
                raise ValueError(f'Infeasible singleton: {block}')
        current = candidate
    return tuple([*result, current])


@dataclass(frozen=True)
class Sortie:
    route: Route
    drone: int
    pack: int
    prep_worker: int
    prep: int
    takeoff: int
    land: int
    post_worker: int
    post: int
    finish: int


@dataclass(frozen=True)
class Charge:
    sortie: int  # index into Schedule.sorties
    charger: int
    start: int
    end: int


@dataclass(frozen=True)
class Schedule:
    sorties: tuple[Sortie, ...]
    charges: tuple[Charge, ...]

    @property
    def makespan(self):
        return max(s.finish for s in self.sorties)

    @property
    def last_landing(self):
        return max(s.land for s in self.sorties)


def dispatch(instance, routes):
    """Schedule the routes in prep-start order; ground handling is postflight first.

    A shortest-ready-charge rule approximates the ground problem. Speculative
    charges on packs never reused are omitted from the returned schedule.
    """
    if not routes or any(r is None for r in routes):
        raise ValueError('Dispatch requires nonempty, feasible routes')
    idle_d = set(range(instance.drones))
    ready_b = set(range(instance.packs))
    idle_w = set(range(instance.workers))
    idle_c = set(range(instance.chargers))
    pending_post, cooled, events = [], [], []
    rows, charges, reused = {}, {}, set()
    previous = {}
    cursor, tick = 0, 0

    def push(when, kind, data):
        heappush(events, (when, kind, data))

    while len(rows) < len(routes) or pending_post or events:
        while events and events[0][0] == tick:
            _, kind, value = heappop(events)
            if kind == 'land':
                heappush(pending_post, (tick, value))
            elif kind == 'worker':
                idle_w.add(value)
            elif kind == 'drone':
                idle_d.add(value)
            elif kind == 'cooled':
                heappush(cooled, (rows[value]['route'].recharge, tick, value))
            elif kind == 'charger':
                idle_c.add(value)
            elif kind == 'pack':
                ready_b.add(value)
        while pending_post and idle_w:
            _, j = heappop(pending_post)
            row = rows[j]
            w = min(idle_w)
            idle_w.remove(w)
            fin = tick + row['route'].removal
            row.update(post_worker=w, post=tick, finish=fin)
            push(fin, 'worker', w)
            push(fin, 'drone', row['drone'])
            if cursor < len(routes):
                push(fin + row['route'].cooling, 'cooled', j)
        while cursor < len(routes) and idle_d and idle_w and ready_b:
            j, rr = cursor, routes[cursor]
            d, w, b = min(idle_d), min(idle_w), min(ready_b)
            idle_d.remove(d)
            idle_w.remove(w)
            ready_b.remove(b)
            if b in previous:
                reused.add(previous[b])
            previous[b] = j
            takeoff = tick + rr.prep
            land = takeoff + rr.flight
            rows[j] = dict(route=rr, drone=d, pack=b, prep_worker=w, prep=tick,
                           takeoff=takeoff, land=land)
            push(takeoff, 'worker', w)
            push(land, 'land', j)
            cursor += 1
        while cursor < len(routes) and cooled and idle_c:
            duration, _, j = heappop(cooled)
            charger = min(idle_c)
            idle_c.remove(charger)
            end = tick + duration
            charges[j] = Charge(j, charger, tick, end)
            push(end, 'charger', charger)
            push(end, 'pack', rows[j]['pack'])
        if events:
            tick = events[0][0]
        elif cursor < len(routes) or pending_post:
            raise RuntimeError('Dispatch stopped before all work was scheduled')
    sorties = tuple(Sortie(**rows[j]) for j in range(len(routes)))
    return Schedule(sorties, tuple(charges[j] for j in sorted(reused)))


def validate(instance, schedule, *, charge_elapsed=None):
    """Audit a claimed complete schedule without replaying the dispatch policy."""
    cover, occupation, by_pack, charge_by = [], {}, {}, {}

    def enter(kind, resource, capacity, start, end):
        if type(resource) is not int or not 0 <= resource < capacity:
            raise ValueError(f'Invalid {kind} ID')
        if type(start) is not int or type(end) is not int or not 0 <= start <= end:
            raise ValueError(f'Invalid {kind} interval')
        if start < end:
            occupation.setdefault((kind, resource), []).append((start, end))

    for j, s in enumerate(schedule.sorties):
        r = route(instance, s.route.blocks)
        if r is None or r != s.route:
            raise ValueError('Infeasible route or inconsistent route data')
        cover.extend(r.blocks)
        if (s.takeoff != s.prep + r.prep or s.land != s.takeoff + r.flight
                or s.post < s.land or s.finish != s.post + r.removal):
            raise ValueError('Inconsistent sortie times')
        enter('drone', s.drone, instance.drones, s.prep, s.finish)
        enter('worker', s.prep_worker, instance.workers, s.prep, s.takeoff)
        enter('worker', s.post_worker, instance.workers, s.post, s.finish)
        if type(s.pack) is not int or not 0 <= s.pack < instance.packs:
            raise ValueError('Invalid pack ID')
        by_pack.setdefault(s.pack, []).append((s.prep, j))
    if sorted(cover) != list(range(len(instance.blocks))):
        raise ValueError('Each block must be covered exactly once')
    for c in schedule.charges:
        if (type(c.sortie) is not int or not 0 <= c.sortie < len(schedule.sorties)
                or c.sortie in charge_by):
            raise ValueError('Unexpected or duplicate recharge')
        s = schedule.sorties[c.sortie]
        elapsed = s.route.recharge if charge_elapsed is None else charge_elapsed(c, s.route.recharge)
        if c.start < s.finish + s.route.cooling or c.end != c.start + elapsed:
            raise ValueError('Recharge starts before pack release/cooldown or has wrong duration')
        enter('charger', c.charger, instance.chargers, c.start, c.end)
        charge_by[c.sortie] = c
    for uses in by_pack.values():
        uses.sort()
        for (_, before), (after_start, _) in zip(uses, uses[1:]):
            if before not in charge_by or charge_by[before].end > after_start:
                raise ValueError('Pack reused before recharge completed')
        if uses[-1][1] in charge_by:
            raise ValueError('Final pack use must not trigger a recharge')
    for (kind, _), intervals in occupation.items():
        intervals.sort()
        if any(a[1] > b[0] for a, b in zip(intervals, intervals[1:])):
            raise ValueError(f'Overlapping {kind} jobs')
    return schedule.makespan
