"""Exact erosion infimum for two finite, scalar rank-size tables.

Inputs are size functions s_Q rather than logarithms. Every comparison has a
bounded clean side; noisy values may be capped at clean_max+1 without changing
scalar order. Prime-wise divisibility is not used as a decision criterion.
"""
from bisect import bisect_right


class Series:
    def __init__(self, births, pairs, name, value_cap=None):
        assert births == sorted(set(births)) and births[0] == 0
        self.births = tuple(births)
        self.times4 = tuple(4*x for x in births)
        self.pairs = pairs
        self.name = name
        self.value_cap = value_cap
        n=len(births)
        assert len(pairs)==n*(n+1)//2
        assert all(v>=1 for v in pairs.values())
        assert pairs[n-1,n-1]==1

    def value(self, i, j):
        return 1 if i<0 else self.pairs[i,j]


def _direction(f, g, epsilon4):
    grid=sorted({-epsilon4-1,0,*g.times4,
                 *(x+epsilon4 for x in f.times4),*(x-epsilon4 for x in f.times4)})
    fs=[bisect_right(f.times4,s-epsilon4)-1 for s in grid]
    ft=[bisect_right(f.times4,t+epsilon4)-1 for t in grid]
    gs=[bisect_right(g.times4,s)-1 for s in grid]
    gt=gs
    count=0
    for i,s in enumerate(grid):
        for j in range(i,len(grid)):
            a=f.value(fs[i],ft[j]); b=g.value(gs[i],gt[j]);count+=1
            if a>b:
                return False, {'direction':f.name+' eroded <= '+g.name,
                    's4':s,'t4':grid[j], 'epsilon4':epsilon4,
                    'left_size_or_lower_bound':a,'right_size':b,
                    'left_is_lower_bound':f.value_cap is not None and a==f.value_cap,
                    'comparisons_until_witness':count}
    return True, {'grid_points':len(grid),'interval_checks':count}


def decision_at4(clean, noisy, epsilon4):
    assert epsilon4>=0
    a,ra=_direction(clean,noisy,epsilon4)
    if not a:return False,ra
    b,rb=_direction(noisy,clean,epsilon4)
    return (True,{'directions':[ra,rb]}) if b else (False,rb)


def distance(clean, noisy, upper2):
    """Return exact d_E in doubled original ticks, plus an infimum certificate.

    Breakpoint order can change only at cross-filtration full differences or
    within-filtration half differences. In doubled ticks all such candidates
    are integers. Sampling epsilon4=2*candidate2+1 checks its right limit,
    strictly before the next critical value. Monotonicity gives the infimum;
    an additional exact-boundary decision records whether it is attained.
    """
    assert upper2>=0
    assert clean.value_cap is None
    assert noisy.value_cap is None or noisy.value_cap>max(clean.pairs.values())
    upper_ok, upper_info=decision_at4(clean,noisy,2*upper2)
    assert upper_ok, upper_info
    candidates={0,upper2}
    for a in clean.births:
        for b in noisy.births:
            value=2*abs(a-b)
            if value<=upper2:candidates.add(value)
    for values in (clean.births,noisy.births):
        for i,a in enumerate(values):
            for b in values[i+1:]:
                value=b-a
                if value<=upper2:candidates.add(value)
    candidates=sorted(candidates); cache={};trace=[]
    def right(index):
        if index not in cache:
            ok,receipt=decision_at4(clean,noisy,2*candidates[index]+1)
            cache[index]=(ok,receipt)
            trace.append({'candidate2':candidates[index],'right_limit_pass':ok})
        return cache[index][0]
    lo,hi=0,len(candidates)-1
    assert right(hi)
    while lo<hi:
        mid=(lo+hi)//2
        if right(mid):hi=mid
        else:lo=mid+1
    value=candidates[lo];assert right(lo)
    attained,boundary=decision_at4(clean,noisy,2*value)
    previous=None
    if lo:
        assert not right(lo-1)
        previous={'candidate2':candidates[lo-1],'right_limit_witness':cache[lo-1][1]}
    return value,{'distance2':value,'attained':attained,'candidate_count':len(candidates),
                  'exact_boundary':boundary,'winning_right_limit':cache[lo][1],
                  'previous_candidate_failure':previous,'search_trace':trace,
                  'upper_bound_check':upper_info,
                  'scalar_order_method':'Noisy sizes capped at cleanmax+1; exact integers, not componentwise prime order.'}
