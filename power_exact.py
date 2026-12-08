"""Exact CP-SAT co-scheduling for small instances (integer seconds)."""
from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from math import ceil
from time import perf_counter
from ortools.sat.python import cp_model

from exact import complete_routes
from spray_core import route, Charge, Sortie, Schedule
from power_core import PoweredPlan, audit, dispatch_power, duration, work_bound, global_bound


def label_intervals(intervals, count):
    """Color the interval graph with at most count indistinguishable resources."""
    ready=[(0,i) for i in range(count)];heapify(ready)
    ans={}
    for start,end,key in sorted(intervals):
        free,lab=heappop(ready)
        if free>start:raise AssertionError('Cumulative schedule not colorable')
        ans[key]=lab
        heappush(ready,(end,lab))
    return ans


@dataclass(frozen=True)
class Exact:
    status: str
    bound: float
    plan: PoweredPlan | None
    runtime_s: float
    conflict: tuple[int,...] | None = None
    design: tuple[int,int,int,int] | None = None


@dataclass(frozen=True)
class Investment:
    """One price vector encoded as cheapest nominal design per capacity class."""
    prices: dict[tuple[int,int,int],tuple[int,tuple[int,int,int,int]]]
    hint: tuple[int,int,int] | None = None
    hint_plan: PoweredPlan | None = None


def solve(ins, cap, modes=(1,2), *, fixed=None, timeout=4, deadline=None,catalogue=None,
          capacity_box=None,investment=None,until=None,on_incumbent=None,on_bound=None):
    start=perf_counter()
    modes=tuple(sorted(set(modes)))
    if not modes or max(modes)>cap:
        raise ValueError('Select modes that fit the bus individually')
    task_count=len(ins.blocks)
    joint=fixed is None
    if capacity_box is not None and (modes!=(2,) or not joint or deadline is None):
        raise ValueError('Capacity cores require the complete, full-rate deadline model')
    if investment is not None and (modes!=(2,) or not joint or deadline is None or capacity_box is not None):
        raise ValueError('Joint cost comparator requires the full-rate complete deadline model')
    if joint:
        choices=[complete_routes(ins) if catalogue is None else catalogue]*task_count
        if investment is None:serial=tuple(route(ins,(i,)) for i in range(task_count))
    else:
        choices=[(r,) for r in fixed]
        serial=fixed
    if investment is None:
        inc=dispatch_power(ins,serial,cap,modes)
        H=audit(ins,inc,cap,modes)
        if deadline is not None:H=min(H,deadline)
    if capacity_box is not None or investment is not None:H=deadline
    J=range(len(choices))
    model=cp_model.CpModel()
    core_vars={}
    if investment is not None:
        data=[(*k,z[0]) for k,z in sorted(investment.prices.items())]
        if not data:raise ValueError('No candidate design in joint cost model')
        v=[model.new_int_var(min(d),max(d),name) for d,name in zip(zip(*data),('packs','slots','workers','cost'))]
        p_var,c_var,w_var,obj=v
        model.add_allowed_assignments(v,data)
        if investment.hint in investment.prices:
            for variable,guess in zip(v,(*investment.hint,investment.prices[investment.hint][0])):
                model.add_hint(variable,guess)
        model.minimize(obj)
    if capacity_box is not None:
        query=(ins.packs,min(ins.packs,ins.chargers,cap//2),min(ins.workers,ins.drones))
        if len(capacity_box)!=len(query) or any(q>m for q,m in zip(query,capacity_box)):
            raise ValueError('The capacity box must contain the query')
        capacities=[]
        for i,(q,hi) in enumerate(zip(query,capacity_box)):
            v=model.new_int_var(1,hi,f'capacity{i}');capacities.append(v)
            if q<hi:
                gate=model.new_bool_var(f'limit{i}')
                model.add(v<=q).only_enforce_if(gate);model.add_assumption(gate)
                core_vars[gate.index]=i
        p_var,c_var,w_var=capacities
    bools=lambda name:[model.new_bool_var(f'{name}{j}') for j in J]
    times=lambda name:[model.new_int_var(0,H,f'{name}{j}') for j in J]
    A,L,R,U,F,S,G=[times(name) for name in ('prep','launch','land','post','finish','charge','ready')]
    y,first,z=[bools(name) for name in ('active','first','reused')]
    ar={(i,j):model.new_bool_var(f'link{i}_{j}') for i in J for j in J if i!=j and (not joint or i<j)}
    x=[[model.new_bool_var(f'route{j}_{r}') for r in range(len(cs))] for j,cs in zip(J,choices)]
    charge_mode=[{m:model.new_bool_var(f'mode{j}_{m}') for m in modes} for j in J]
    intervalsD=[];intervalsW=[];intervalsC=[];demand=[]
    T=model.new_int_var(0,H,'makespan')
    for j,cs in zip(J,choices):
        model.add(sum(x[j])==y[j])
        if not joint:model.add(y[j]==1)
        weighted=lambda attr:sum(v*getattr(r,attr) for v,r in zip(x[j],cs))
        model.add(L[j]==A[j]+weighted('prep'))
        model.add(R[j]==L[j]+weighted('flight'))
        model.add(U[j]>=R[j])
        model.add(F[j]==U[j]+weighted('removal'))
        model.add(F[j]<=T)
        model.add(A[j]==0).only_enforce_if(y[j].Not())
        model.add(U[j]==0).only_enforce_if(y[j].Not())
        model.add(S[j]==0).only_enforce_if(z[j].Not())
        model.add(G[j]==0).only_enforce_if(z[j].Not())
        sizes=[model.new_int_var(0,H,f'{name}length{j}') for name in ('d','wa','wb')]
        model.add(sizes[0]==F[j]-A[j]); model.add(sizes[1]==L[j]-A[j]); model.add(sizes[2]==F[j]-U[j])
        intervalsD.append(model.new_optional_interval_var(A[j],sizes[0],F[j],y[j],f'd{j}'))
        intervalsW.extend((model.new_optional_interval_var(A[j],sizes[1],L[j],y[j],f'w{j}a'),
                           model.new_optional_interval_var(U[j],sizes[2],F[j],y[j],f'w{j}b')))
        model.add(first[j]+sum(v for (i,k),v in ar.items() if k==j)==y[j])
        model.add(sum(v for (i,k),v in ar.items() if i==j)==z[j])
        model.add(z[j]<=y[j])
        model.add(sum(charge_mode[j].values())==z[j])
        model.add(S[j]>=F[j]+weighted('cooling')).only_enforce_if(z[j])
        for m,mv in charge_mode[j].items():
            length=model.new_int_var(0,max(duration(ins,r,m) for r in cs),f'duration{j}_{m}')
            model.add(length==sum(v*duration(ins,r,m) for v,r in zip(x[j],cs)))
            intervalsC.append(model.new_optional_interval_var(S[j],length,G[j],mv,f'c{j}_{m}'))
            demand.append(m)
    for (i,j),v in ar.items():model.add(G[i]<=A[j]).only_enforce_if(v)
    variable_capacity=capacity_box is not None or investment is not None
    model.add(sum(first)<=(p_var if variable_capacity else ins.packs))
    for i in range(task_count):
        model.add(sum(v for j in J for v,r in zip(x[j],choices[j]) if i in r.blocks)==1)
    if joint:
        model.add(A[0]==0)
        for j in range(len(choices)-1):
            model.add(y[j]>=y[j+1])
            model.add(A[j]<=A[j+1]).only_enforce_if(y[j+1])
    else:
        model.add(T>=work_bound(ins,fixed,cap,modes))
    model.add_cumulative(intervalsD,[1]*len(intervalsD),ins.drones)
    if not variable_capacity:
        model.add_cumulative(intervalsW,[1]*len(intervalsW),ins.workers)
        model.add_cumulative(intervalsC,[1]*len(intervalsC),ins.chargers)
        model.add_cumulative(intervalsC,demand,cap)
        model.add(T>=global_bound(ins,cap,modes))
    else:
        # Full-rate, identical chargers. Do not add a probe-specific workload
        # bound in the core model: it would persist after relaxing a capacity.
        model.add_cumulative(intervalsW,[1]*len(intervalsW),w_var)
        model.add_cumulative(intervalsC,[1]*len(intervalsC),c_var)
    if investment is not None and investment.hint_plan is not None and investment.hint in investment.prices:
        schedule=investment.hint_plan.schedule
        order=sorted(range(len(schedule.sorties)),key=lambda i:(schedule.sorties[i].prep,i))
        charge_by={c.sortie:c for c in schedule.charges}
        ranks={r:i for i,r in enumerate(choices[0])}
        route_ranks=[ranks.get(schedule.sorties[i].route) for i in order]
        # The active routes in a seed must belong to the supplied catalogue.
        # If a distinct distance-dominating order replaced one, keep the capacity hint only.
        if all(r is not None for r in route_ranks) and len(order)<=len(choices):
            predecessor={};last={}
            for j,i in enumerate(order):
                kr=schedule.sorties[i].pack
                if kr in last:predecessor[j]=last[kr]
                last[kr]=j
            arcs={(i,j) for j,i in predecessor.items()}
            for j in J:
                yes=j<len(order)
                r=schedule.sorties[order[j]] if yes else None
                c=charge_by.get(order[j]) if yes else None
                model.add_hint(y[j],int(yes));model.add_hint(first[j],int(yes and j not in predecessor))
                model.add_hint(z[j],int(c is not None))
                for var,val in zip((A[j],L[j],R[j],U[j],F[j],S[j],G[j]),
                    (r.prep,r.takeoff,r.land,r.post,r.finish,c.start if c else 0,c.end if c else 0) if yes else (0,)*7):
                    model.add_hint(var,val)
                model.add_hint(charge_mode[j][2],int(c is not None))
                for k,v in enumerate(x[j]):model.add_hint(v,int(yes and k==route_ranks[j]))
            for ij,v in ar.items():model.add_hint(v,int(ij in arcs))
            model.add_hint(T,schedule.makespan)
    if deadline is None:model.minimize(T)
    slv=cp_model.CpSolver()
    remaining=timeout if until is None else min(timeout,until-perf_counter())
    if remaining<=0:return Exact('UNKNOWN',0.,None,perf_counter()-start)
    slv.parameters.max_time_in_seconds=remaining
    slv.parameters.num_workers=1
    if on_bound is not None:
        if investment is None:
            raise ValueError('Objective bounds require an investment model')
        slv.best_bound_callback=lambda v:on_bound(ceil(v-1e-7))
    if on_incumbent is not None:
        if investment is None:raise ValueError('Incumbent stream requires investment model')
        class Observer(cp_model.CpSolverSolutionCallback):
            def on_solution_callback(self):
                design,plan=decode(self.value)
                on_incumbent(design,plan)
        observer=Observer()
    else:observer=None

    def decode(val):
        design=None
        if investment is not None:
            price,design=investment.prices[val(p_var),val(c_var),val(w_var)]
            if price!=val(obj):raise AssertionError('Selected configuration disagrees with objective')
            from certificates import weakened
            local=weakened(ins,design)
        else:local=ins
        active=[i for i in J if val(y[i])]
        next_arc={i:j for (i,j),v in ar.items() if val(v)}
        pack={}
        for b,i in enumerate(j for j in active if val(first[j])):
            while i is not None:
                if i in pack:raise AssertionError('Cyclic pack link')
                pack[i]=b; i=next_arc.get(i)
        assert len(pack)==len(active)
        d=label_intervals([(val(A[i]),val(F[i]),i) for i in active],local.drones)
        w=label_intervals([(val(A[i]),val(L[i]),(i,0)) for i in active]+
                          [(val(U[i]),val(F[i]),(i,1)) for i in active],local.workers)
        c=label_intervals([(val(S[i]),val(G[i]),i) for i in active if val(z[i])],local.chargers)
        rows=[];charges=[];used=[]
        for idx,i in enumerate(active):
            r=next(r for var,r in zip(x[i],choices[i]) if val(var))
            rows.append(Sortie(r,d[i],pack[i],w[i,0],val(A[i]),val(L[i]),val(R[i]),w[i,1],val(U[i]),val(F[i])))
            if val(z[i]):
                charges.append(Charge(idx,c[i],val(S[i]),val(G[i])))
                used.append(next(m for m,v in charge_mode[i].items() if val(v)))
        return design,PoweredPlan(Schedule(tuple(rows),tuple(charges)),tuple(used))

    status=slv.solve(model,observer)
    if status not in (cp_model.OPTIMAL,cp_model.FEASIBLE):
        if investment is not None:
            if status==cp_model.INFEASIBLE:return Exact('INFEASIBLE_COST',float('inf'),None,perf_counter()-start)
            if status==cp_model.UNKNOWN:return Exact('UNKNOWN',ceil(slv.best_objective_bound-1e-7),None,perf_counter()-start)
            raise RuntimeError(slv.status_name(status))
        if deadline is not None and status==cp_model.INFEASIBLE:
            core=None if capacity_box is None else tuple(sorted(core_vars[k] for k in
                   slv.sufficient_assumptions_for_infeasibility()))
            return Exact('INFEASIBLE_DEADLINE',deadline+1,None,perf_counter()-start,core)
        if status!=cp_model.UNKNOWN:raise RuntimeError(slv.status_name(status))
        if deadline is not None:
            return Exact('UNKNOWN',0.,None,perf_counter()-start)
        return Exact('time limit; dispatch only',slv.best_objective_bound,inc,perf_counter()-start)
    design,ans=decode(slv.value)
    if design is not None:
        from certificates import weakened
        ins=weakened(ins,design);cap=design[2];price=slv.value(obj)
    val_time=audit(ins,ans,cap,modes)
    if investment is not None:
        if val_time>deadline:raise AssertionError('Joint sizing returned a late incumbent')
        lo=ceil(slv.best_objective_bound-1e-7)
        if lo>price:raise AssertionError('CP cost bound exceeds a validated incumbent')
        return Exact(slv.status_name(status),lo,ans,perf_counter()-start,design=design)
    if deadline is not None:
        if val_time>deadline:raise AssertionError('Deadline feasibility witness is late')
        return Exact('FEASIBLE_DEADLINE',0.,ans,perf_counter()-start)
    if val_time!=int(slv.objective_value):raise AssertionError('Objective does not match checked schedule')
    return Exact(slv.status_name(status),slv.best_objective_bound,ans,perf_counter()-start)
