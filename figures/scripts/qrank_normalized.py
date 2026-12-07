#!/usr/bin/env python3
"""Exact report postprocessing: r_Q = log_{|Q|} s_Q, then Mobius inversion.

No solver is called. Source cardinalities and factored cardinalities are kept
unchanged. Prime exponent vectors make zero tests and reconstruction exact;
floats are used only for the plotted ordinates.
"""
from __future__ import annotations
import csv
import hashlib
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
DISPLAY_IDS = {'D8':'D4', 'D16':'D8', 'D18':'D9'}
ORDERS = {p['Q']:p['order'] for p in json.loads((BASE/'data/reference-models.json').read_text())['probes']}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def primes(n):
    out=[]; p=2
    while p*p <= n:
        if n%p == 0:
            out.append(p)
            while n%p == 0: n//=p
        p+=1
    if n>1: out.append(n)
    return tuple(out)


def vector(value, basis):
    """Factor an integer or validate its already stored prime exponents."""
    if isinstance(value, dict):
        d={int(p):int(e) for p,e in value.items() if int(e)}
        assert set(d).issubset(basis) and all(e>=0 for e in d.values())
        return tuple(d.get(p,0) for p in basis)
    n=int(value); assert n>=1
    out=[]
    for p in basis:
        e=0
        while n%p == 0: n//=p; e+=1
        out.append(e)
    assert n==1, ('unexpected prime divisor', value, basis)
    return tuple(out)


def exact_expression(v, basis, order):
    terms=[(str(p) if e==1 else f'{p}^{e}') for p,e in zip(basis,v,strict=True) if e]
    return '0' if not terms else f'log_{order}('+' * '.join(terms)+')'


def approximate(v, basis, order):
    return math.fsum(e*math.log(p) for p,e in zip(basis,v,strict=True))/math.log(order)


def weight_fields(v,basis,order):
    return {'weight_prime_exponents':{str(p):e for p,e in zip(basis,v,strict=True) if e},
            'weight_exact':exact_expression(v,basis,order),
            'weight_approximation':approximate(v,basis,order)}


def invert(table,basis,order):
    """Invert exponent vectors on a finite full upper triangle, then rebuild it."""
    n=len(table); zero=(0,)*len(basis)
    assert all(len(row)==n-i for i,row in enumerate(table))
    def get(i,j): return table[i][j-i] if 0<=i<=j<n else zero
    bars=[]; zero_intervals=0
    for birth in range(n):
        for death in range(birth+1,n+1):
            entries=[get(birth,death-1),get(birth-1,death-1),get(birth,death),get(birth-1,death)]
            mu=tuple(a-b-c+d for a,b,c,d in zip(*entries,strict=True))
            assert all(e>=0 for e in mu), (birth,death,mu)
            if any(mu):
                bars.append({'birth':birth,'death':None if death==n else death,
                             **weight_fields(mu,basis,order)})
            else: zero_intervals+=1
    checks=0
    for i in range(n):
        for j in range(i,n):
            rebuilt=tuple(sum(b['weight_prime_exponents'].get(str(p),0) for b in bars
                              if b['birth']<=i and (b['death'] is None or j<b['death'])) for p in basis)
            assert rebuilt==get(i,j), (i,j,rebuilt,get(i,j))
            checks+=1
    return bars,checks,zero_intervals


def write_bar_csv(path,payload):
    with path.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['case','Q_internal','Q_display','Q_order','birth_stage','death_stage',
                    'birth_scale','death_scale','weight_prime_exponents','exact_weight','approximate_weight'])
        for c in payload['cases']:
            for q,probe in c['probes'].items():
                for b in probe.get('bars',[]):
                    w.writerow([c['id'],q,DISPLAY_IDS.get(q,q),ORDERS[q],b['birth'],b['death'],
                                c['scales'][b['birth']]/c['distance_scale'],
                                '' if b['death'] is None else c['scales'][b['death']]/c['distance_scale'],
                                json.dumps(b['weight_prime_exponents'],sort_keys=True),b['weight_exact'],
                                format(b['weight_approximation'],'.16g')])




