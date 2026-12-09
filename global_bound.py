"""Route-free full-rate lower bounds and integer-checked LP certificates."""
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, floor, isfinite, isqrt

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from spray_core import route

UNIT = 1000  # millis of distance, time, volume or energy in its native unit
DUAL = 10**7
MODEL = 'radial-terminal-workload-v1'


def q(x):
    return Fraction(x)


def lo(x):
    # One extra unit guards the original model's floating inputs and arithmetic.
    return max(0, floor(q(x)*UNIT)-1)


def hi(x):
    return ceil(q(x)*UNIT)+1


@dataclass(frozen=True)
class Program:
    limits: tuple
    ine: tuple
    rhs: tuple
    eq: tuple
    erhs: tuple

    def certificate(self, u, v):
        if len(u)!=len(self.rhs) or len(v)!=len(self.erhs):
            raise ValueError('Certificate length does not match the model')
        if any(type(z)!=int or z>0 for z in u) or any(type(z)!=int for z in v):
            raise ValueError('Dual weights must be integers of the stated signs')
        rc=[0]*len(self.limits)
        rc[0]=DUAL
        bound=0
        for parts, rhs, multipliers in ((self.ine,self.rhs,u),(self.eq,self.erhs,v)):
            for row,b,w in zip(parts,rhs,multipliers):
                if not w:
                    continue
                bound+=w*b
                for j,a in row.items():
                    rc[j]-=w*a
        return bound+sum(min(0,r)*limit for r,limit in zip(rc,self.limits))

    def check_point(self, x):
        def dot(row):
            return sum(a*x[j] for j,a in row.items())
        return (len(x)==len(self.limits)
                and all(0<=a<=b for a,b in zip(x,self.limits))
                and all(dot(r)<=b for r,b in zip(self.ine,self.rhs))
                and all(dot(r)==b for r,b in zip(self.eq,self.erhs)))

    def optimize(self, time_limit=None):
        def m(rows):
            values=[]; ix=[]; space=[0]
            for row in rows:
                values.extend(row.values());ix.extend(row)
                space.append(len(values))
            return csr_matrix((values,ix,space),shape=(len(rows),len(self.limits)),
                              dtype=float)
        c=np.zeros(len(self.limits)); c[0]=1.
        res=linprog(c,A_ub=m(self.ine),b_ub=self.rhs,A_eq=m(self.eq),b_eq=self.erhs,
                    bounds=list(zip([0]*len(self.limits),self.limits)),method='highs',
                    options={} if time_limit is None else {'time_limit':time_limit})
        if not res.success:
            # A floating infeasibility report is not a global rejection.
            return 0,None,str(res.message)
        u=tuple(min(0,round(float(z)*DUAL)) for z in res.ineqlin.marginals)
        v=tuple(round(float(z)*DUAL) for z in res.eqlin.marginals)
        cert=self.certificate(u,v)
        return max(0,-(-cert//DUAL)),(u,v),None


class Workload:
    """Precompute an optimistic cover of all possible routes; no catalogue needed."""
    def __init__(self, ins, buckets=6):
        if buckets<1:
            raise ValueError('At least one radial band is needed')
        n=len(ins.blocks)
        coords=(*ins.depot,*(v for b in ins.blocks for v in (b.x,b.y)))
        positive=(ins.tank,ins.usable_energy,ins.speed,ins.refill_rate,ins.charge_rate,
                  *(v for b in ins.blocks for v in (b.liquid,b.energy)))
        if (not 1<=n<=512 or any(not isfinite(v) or abs(v)>100_000 for v in coords)
            or any(not isfinite(v) or not .001<=v<=10_000 for v in positive)
            or not 0<=ins.cruise_energy_per_m<=100
            or not 0<=ins.energy_overhead<=10_000):
            raise ValueError('Outside the prototype validated parameter envelope')
        radius=[]
        for b in ins.blocks:
            d2=sum((q(x)-q(y))**2 for x,y in zip((b.x,b.y),ins.depot))
            radius.append(max(0,isqrt(floor(d2*UNIT**2))-1))
        order=sorted(range(n),key=lambda i:radius[i])
        step=ceil(n/min(buckets,n))
        groups=[order[i:i+step] for i in range(0,n,step)]
        g=len(groups)
        idx={i:h for h,items in enumerate(groups) for i in items}
        self.ins=ins; self.groups=groups; self.idx=idx
        self.y={(h,k):1+2*h+k for h in range(g) for k in range(2)}
        self.x={}
        for h in range(g):
            for i in order:
                if idx[i]<=h:
                    for k in range(2):
                        self.x[i,h,k]=1+2*g+len(self.x)
        self.nvar=1+len(self.y)+len(self.x)
        singleton=[route(ins,(i,)) for i in range(n)]
        # All singletons, one drone/worker/pack/port, charged between each pair.
        self.serial=sum(r.prep+r.flight+r.removal+r.cooling+r.recharge for r in singleton)
        self.eq=[];self.erhs=[];self.ine=[];self.rhs=[]
        def row(parts, rhs=0, eq=False):
            (self.eq if eq else self.ine).append(dict(parts))
            (self.erhs if eq else self.rhs).append(rhs)
        volume=[lo(b.liquid) for b in ins.blocks]; energy=[lo(b.energy) for b in ins.blocks]
        blockcrew=[lo(q(b.liquid)/q(ins.refill_rate)) for b in ins.blocks]
        blockcharge=[lo(q(b.energy)/q(ins.charge_rate)) for b in ins.blocks]
        Q,E=hi(ins.tank),hi(ins.usable_energy)
        for i in range(n):
            row(((self.x[i,h,k],1) for h in range(idx[i],g) for k in range(2)),1,True)
        minutes=[2*q(min(radius[i] for i in items))/UNIT for items in groups]
        base_energy=[q(ins.energy_overhead)+m*q(ins.cruise_energy_per_m) for m in minutes]
        self.crew={};self.drone={};self.charger={};self.pack={};self.last={}
        for h,items in enumerate(groups):
            tr=lo(minutes[h]/q(ins.speed))
            re=lo(base_energy[h]/q(ins.charge_rate))
            staff=(ins.prep_fixed+ins.removal)*UNIT
            for k in range(2):  # 0: final use of a pack; 1: pack is reused later
                y=self.y[h,k]
                supported=[(i,self.x[i,h,k]) for i in order if idx[i]<=h]
                row([(y,-Q),*((j,volume[i]) for i,j in supported)])
                row([(y,lo(base_energy[h])-E),*((j,energy[i]) for i,j in supported)])
                row([(y,1),*((self.x[i,h,k],-1) for i in items)])
                for i,j in supported:
                    row(((j,1),(y,-1)))
                    self.crew[j]=blockcrew[i]
                    self.drone[j]=blockcrew[i]+ins.blocks[i].service*UNIT
                    self.charger[j]=k*blockcharge[i]
                    self.pack[j]=self.drone[j]+self.charger[j]
                self.crew[y]=staff
                self.drone[y]=staff+ins.flight_overhead*UNIT+tr
                self.charger[y]=k*re
                self.pack[y]=self.drone[y]+k*(ins.cooling*UNIT+re)
                if not k:
                    self.last[y]=1
        # All blocks beyond a radial shell require an integer number of sorties.
        # A route in the tail cannot spend less than the shell's fixed energy.
        self.tail_counts=[]
        for h in range(g):
            tail=[i for i in order if idx[i]>=h]
            limit=E-lo(base_energy[h])
            if limit<=0:
                raise ValueError('Invalid optimistic residual energy capacity')
            minimum=max(1,-(-sum(volume[i] for i in tail)//Q),
                          -(-sum(energy[i] for i in tail)//limit))
            self.tail_counts.append(minimum)
            row(((self.y[j,k],-1) for j in range(h,g) for k in range(2)),-minimum)
        # A complete charge cannot occur until some sortie ends and then must
        # finish before a next sortie with this battery starts.
        self.min_duty=min(ins.prep_fixed+ins.flight_overhead+ins.removal+b.service+
            (lo(q(b.liquid)/q(ins.refill_rate))+lo(2*q(radius[i])/UNIT/q(ins.speed)))//UNIT
            for i,b in enumerate(ins.blocks))
        self.n=n

    def build(self, packs, slots, crew, *, charge_window=True):
        if not (packs>=1 and slots>=1 and crew>=1):
            raise ValueError('Full-rate model requires positive resources')
        offset=0
        if charge_window and self.tail_counts[0]>packs:
            offset=2*self.min_duty+self.ins.cooling
        added=({**self.crew,0:-crew*UNIT},{**self.drone,0:-self.ins.drones*UNIT},
               {**self.pack,0:-packs*UNIT},{**self.charger,0:-slots*UNIT},self.last)
        return Program(tuple([self.serial]+[self.n]*len(self.y)+[1]*len(self.x)),
                       tuple(self.ine)+added,
                       tuple(self.rhs)+(0,0,0,-offset*slots*UNIT,packs),
                       tuple(self.eq),tuple(self.erhs))

    def lift(self, plan):
        # For a witness longer than the serial upper bound we do not need it
        # to lower-bound the optimum. Its route rows should still be feasible.
        sc=plan.schedule
        reused={a.sortie for a in sc.charges}
        v=[0]*self.nvar; v[0]=plan.makespan
        for j,s in enumerate(sc.sorties):
            h=max(self.idx[i] for i in s.route.blocks)
            k=int(j in reused)
            v[self.y[h,k]]+=1
            for i in s.route.blocks:
                v[self.x[i,h,k]]=1
        return v
