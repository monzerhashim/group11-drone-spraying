"""Scheduling laboratory for an effective shared depot power budget.

This is not a charger control or an electrical installation specification.
"""
from dataclasses import dataclass
from heapq import heappush, heappop
from math import ceil
from collections import defaultdict

from spray_core import Charge, Schedule, Sortie, validate


@dataclass(frozen=True)
class PoweredPlan:
    schedule: Schedule
    units: tuple[int, ...]

    @property
    def makespan(self):
        return self.schedule.makespan


def duration(ins, route, mode):
    """Charge at either full or half modeled effective rate."""
    return ceil(route.energy / (ins.charge_rate * mode / 2))


def audit(ins, result, cap, modes=(1,2)):
    times = result.schedule
    if len(times.charges)!=len(result.units):
        raise ValueError('Missing mode for a charge')
    levels={}
    bus=defaultdict(int)
    for c, mode in zip(times.charges,result.units):
        if mode not in modes: raise ValueError('Unknown or forbidden charge mode')
        levels[c.sortie]=mode
        bus[c.start]+=mode
        bus[c.end]-=mode
    active=0
    for t in sorted(bus):
        active+=bus[t]
        if active>cap or active<0:raise ValueError('Depot power exceeded')
    if active:
        raise ValueError('Unbalanced power intervals')
    return validate(ins,times,charge_elapsed=lambda c, _:duration(ins,times.sorties[c.sortie].route,levels[c.sortie]))


def throughput(ins,cap,modes):
    effective = min(cap, ins.chargers*max(modes), ins.packs*max(modes))*ins.charge_rate/2
    if len(modes)==1:
        effective=min(ins.chargers,ins.packs,cap//modes[0])*modes[0]*ins.charge_rate/2
    return effective


def global_bound(ins,cap,modes=(1,2)):
    """Valid before selecting any routes, for the additive-energy model."""
    vols=sum(i.liquid for i in ins.blocks)
    count=max(1,ceil(vols/ins.tank-1e-8))
    flight=sum(i.service for i in ins.blocks)/ins.drones
    crew=(count*(ins.prep_fixed+ins.removal)+vols/ins.refill_rate)/ins.workers
    mandatory=max(0.,sum(i.energy for i in ins.blocks)-ins.packs*ins.usable_energy)
    return ceil(max(flight,crew,mandatory/throughput(ins,cap,modes))-1e-8)


def work_bound(ins,routes,cap,modes=(1,2)):
    """Valid for this fixed set of routes; not a lower bound across other route sets."""
    flight = sum(r.prep+r.flight+r.removal for r in routes)/ins.drones
    crew = sum(r.prep+r.removal for r in routes)/ins.workers
    energy = sum(sorted(r.energy for r in routes)[:max(0,len(routes)-ins.packs)])
    effective = throughput(ins,cap,modes)
    return ceil(max(flight,crew,energy/effective)-1e-8)


def dispatch_power(ins,routes,cap,modes=(1,2),policy='fast'):
    """Greedy feasible nonpreemptive decoder using its current residual bus budget."""
    modes=tuple(sorted(set(modes)))
    if not modes or min(modes)>cap or policy not in ('fast','pair'):
        raise ValueError('No charge mode fits the modeled supply or invalid policy')
    drones=set(range(ins.drones)); packs=set(range(ins.packs))
    crew=set(range(ins.workers)); plugs=set(range(ins.chargers))
    pending=[]; cooled=[]; events=[]
    sorties=[]; charging={}; reused=set(); prior={}
    t=0; draw=0
    while len(sorties)<len(routes) or pending or events:
        while events and events[0][0]==t:
            _,kind,v=heappop(events)
            if kind=='land':heappush(pending,(t,v))
            elif kind=='worker':crew.add(v)
            elif kind=='drone':drones.add(v)
            elif kind=='cool':heappush(cooled,(sorties[v]['route'].energy,t,v))
            elif kind=='charge':
                task,mode=charging[v]
                draw-=mode; plugs.add(task.charger); packs.add(sorties[v]['pack'])
        while pending and crew:
            _,j=heappop(pending); r=sorties[j]; w=min(crew);crew.remove(w)
            fin=t+r['route'].removal
            r.update(post_worker=w,post=t,finish=fin)
            heappush(events,(fin,'worker',w));heappush(events,(fin,'drone',r['drone']))
            if len(sorties)<len(routes):heappush(events,(fin+r['route'].cooling,'cool',j))
        while len(sorties)<len(routes) and crew and drones and packs:
            j=len(sorties); r=routes[j]; d,w,b=min(drones),min(crew),min(packs)
            drones.remove(d);crew.remove(w);packs.remove(b)
            if b in prior:reused.add(prior[b])
            prior[b]=j
            a=t+r.prep; l=a+r.flight
            sorties.append(dict(route=r,drone=d,pack=b,prep_worker=w,prep=t,takeoff=a,land=l))
            heappush(events,(a,'worker',w));heappush(events,(l,'land',j))
        while len(sorties)<len(routes) and cooled and plugs and cap-draw>=modes[0]:
            affordable=[m for m in modes if m<=cap-draw]
            m=max(affordable)
            if policy=='pair' and len(plugs)>1 and len(cooled)>1 and cap-draw-m<modes[0]:
                possible=[v for v in affordable if cap-draw-v>=modes[0]]
                if possible:m=max(possible)
            _,_,j=heappop(cooled);c=min(plugs);plugs.remove(c);draw+=m
            end=t+duration(ins,sorties[j]['route'],m)
            charging[j]=(Charge(j,c,t,end),m)
            heappush(events,(end,'charge',j))
        if events:t=events[0][0]
        elif len(sorties)<len(routes) or pending:raise RuntimeError('Dispatch deadlock')
    picked=[charging[j] for j in sorted(reused)]
    out=PoweredPlan(Schedule(tuple(Sortie(**s) for s in sorties),tuple(c for c,_ in picked)),
                    tuple(m for _,m in picked))
    return out
