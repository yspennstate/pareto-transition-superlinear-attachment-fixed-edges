#!/usr/bin/env python3
"""Reproducible this paper checks. Numerical checks support, but do not prove, the theorems.
Run: python3 explore.py --output checks/results.json
Dependencies: numpy, scipy (available in the assignment environment).
"""
import argparse
import heapq
import hashlib
import itertools
import json
import math
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import gamma, gammaln, zeta


def laplace_prefix(j, lam, p, q, offset=1):
    rates = np.arange(offset, offset+j, dtype=float)**p
    def integrand(z):
        return math.exp(-float(np.log1p(lam*z**(1/q)/rates).sum()))
    return quad(integrand, 0, 1, epsabs=2e-11, epsrel=2e-9, limit=500)


def laplace_sum(n, lam, p, q, offset=1):
    rates = np.arange(offset, offset+n, dtype=float)**p
    def integrand(z):
        return float(np.exp(-np.cumsum(np.log1p(lam*z**(1/q)/rates))).sum())
    return quad(integrand, 0, 1, epsabs=2e-10, epsrel=2e-9, limit=500)


def constants(p, q, offset=1):
    s = (q + 1/(p-1))/2
    r = math.floor(s)+1
    c = (p-1)/4
    delta = min(q, 1)/2
    logD = (s*(math.log(s)-1-math.log(c)) + math.log(q/(q-s))
            + p*s*math.log(r+offset-1) + gammaln(r-s)-gammaln(r))
    logD0 = (delta*(math.log(delta)-1-math.log(c)) + math.log(q/(q-delta))
             + p*delta*math.log(offset) + gammaln(1-delta))
    return s,r,c,math.exp(logD),delta,math.exp(logD0)


def analytic_bound_checks():
    rows=[]
    for p,q in [(1.05,25.0),(1.25,5.0),(1.5,3.0),(2,1.0001),
                (2,1.5),(3,1),(4,.5),(10,.2),(2,2)]:
        assert q*(p-1)>1
        for a in [1,3]:
            s,r,c,D,delta,D0=constants(p,q,a)
            assert 0<s<q and r>s and (p-1)*s>1
            minimum=max(r,math.ceil(2*c))
            for n in sorted(set([max(minimum,2),max(minimum,5),
                                 max(minimum,20),max(minimum,100)])):
                lam=c*n**(p-1)
                b,eb=laplace_prefix(n,lam,p,q,a)
                A,eA=laplace_sum(n,lam,p,q,a)
                bbound=D*n**(-(p-1)*s)
                Abound=(r-1)*D0*n**(-(p-1)*delta)+D*n**(1-(p-1)*s)
                assert b<=bbound+10*eb+1e-10
                assert A<=Abound+10*eA+1e-9
                # Y_n uses unshifted unit-fitness tails even for offset a>1.
                assert n>=2*c
                J=max(10000,10*n)
                j=np.arange(n+1,J+1,dtype=float)
                log_partial=float((-np.log1p(-lam/j**p)).sum())
                tail_upper=lam*J**(1-p)/(p-1)/(1-lam/(J+1)**p)
                assert log_partial<=.5+1e-12
                assert log_partial+tail_upper<=.5+1e-8
                rows.append(dict(p=p,q=q,offset=a,n=n,b=b,b_error=eb,
                                 b_upper=bbound,A=A,A_error=eA,A_upper=Abound,
                                 log_mgf_upper_enclosure=log_partial+tail_upper,
                                 log_mgf_universal_bound=.5))
    # Check elementary integral bounds, including p close to 1 and large p.
    moment_rows=[]
    for p in [1.01,1.1,1.5,2,3,10]:
        for n in [1,2,10,100,10000]:
            mu=float(zeta(p,n+1))
            variance=float(zeta(2*p,n+1))
            assert (n+1)**(1-p)/(p-1)<=mu*(1+2e-12)
            assert mu<=n**(1-p)/(p-1)*(1+2e-12)
            assert variance<=n**(1-2*p)/(2*p-1)*(1+2e-12)
            moment_rows.append(dict(p=p,n=n,mean=mu,variance=variance))
    # Explicit negative Gamma moment bound checked by a second integral.
    neg_rows=[]
    for s,r in [(.2,1),(.5,1),(1,2),(1.5,2),(3,4),(5.2,6)]:
        val,err=quad(lambda x:x**(r-1-s)*math.exp(-x)/gamma(r),0,np.inf,
                     epsabs=2e-10,limit=400)
        exact=float(gamma(r-s)/gamma(r))
        assert abs(val-exact)<max(20*err,1e-8)
        neg_rows.append(dict(s=s,r=r,numerical=val,exact=exact))
    return dict(laplace_bounds=rows,tail_moments=moment_rows,negative_gamma=neg_rows)


def exact_kernel():
    # Third vertex, m=2, p=2, received degree, deterministic W1=W2=1.
    init=(2,0)
    probs={}
    for seq in itertools.product(range(2),repeat=2):
        d=list(init);pr=Q(1)
        for v in seq:
            weights=[Q((x+1)**2) for x in d]
            pr*=weights[v]/sum(weights);d[v]+=1
        probs[''.join(str(v+1) for v in seq)]=str(pr)
    assert sum(Q(v) for v in probs.values())==1
    assert probs=={'11':'72/85','12':'9/170','21':'9/130','22':'2/65'}
    return dict(ordered_probabilities=probs,frozen_probability_11='81/100',
                sequential_probability_11='72/85',
                received_first_root='9/10',total_degree_first_root='1/2')


def record_segments(addr):
    starts=[];mx=0
    for i,x in enumerate(addr):
        if x>mx: starts.append(i);mx=x
    return [(i,starts[k+1] if k+1<len(starts) else len(addr),addr[i])
            for k,i in enumerate(starts)]


def primitives(addr,weighted=False):
    ans=[]
    for start,end,n in record_segments(addr):
        # node at depth start is segment ancestor; terminal is depth end.
        prim={('E',addr[:start],j) for j in range(n+1,max(addr)+5)}
        if weighted: prim.add(('W',addr[:start]))
        for depth in range(start+1,end+1):
            node=addr[:depth]
            count=addr[depth] if depth<end else n
            prim.add(('W',node))
            prim.update(('E',node,j) for j in range(1,count+1))
        ans.append(prim)
    return ans


def independence_audit(rng):
    addresses=0;weighted_overlaps=0
    for length in range(1,7):
        for addr in itertools.product(range(1,5),repeat=length):
            addresses+=1
            ps=primitives(addr)
            for i,j in itertools.combinations(range(len(ps)),2):
                assert not ps[i]&ps[j],(addr,ps[i]&ps[j])
            ws=primitives(addr,weighted=True)
            if any(ws[i]&ws[j] for i,j in itertools.combinations(range(len(ws)),2)):
                weighted_overlaps+=1
    assert primitives((2,3),True)[0]&primitives((2,3),True)[1]=={('W',(2,))}
    # Independently verify the deterministic event inclusion on sampled finite
    # primitive arrays. Truncated lifetimes define a finite algebraic check.
    tested=0;record_cases=0
    J=80
    for _ in range(30000):
        h=int(rng.integers(1,9));addr=tuple(int(x) for x in rng.integers(1,8,h))
        p=float(rng.choice([1.2,2,3]));q=float(rng.choice([.4,1,3]))
        E=rng.exponential(size=(h+1,J));W=(1-rng.random(h+1))**(-1/q)
        rates=np.arange(1,J+1,dtype=float)**p
        prefix=np.cumsum(E/rates,axis=1)/W[:,None]
        births=np.zeros(h+1)
        for d in range(1,h+1): births[d]=births[d-1]+prefix[d-1,addr[d-1]-1]
        explosions=births+prefix[:,-1]
        tested+=1
        if explosions[-1]<min(explosions[:-1]):
            record_cases+=1
            for start,end,n in record_segments(addr):
                left=births[end]-births[start+1]+prefix[end,n-1]
                right=float((E[start,n:]/rates[n:]).sum())
                assert left<=right+1e-11,(addr,start,end,left,right)
    assert record_cases>100
    return dict(addresses_checked=addresses,weighted_tail_overlap_addresses=weighted_overlaps,
                explicit_overlap="address (2,3): W_(2) is shared if RHS tails retain fitness",
                primitive_samples=tested,record_event_cases=record_cases,
                disjoint_after_unweighting=True)


def p2_negative_moment(q):
    return float(4*gamma(2*q+1)*(1-2**(-(2*q+1)))*zeta(2*q+1)/(gamma(q)*math.pi**(2*q)))


def lifetime_checks(rng):
    kappa_rows=[]
    for q in [.25,.5,1,2,3]:
        # Mellin integral of the exact p=2 Laplace transform, independent of formula.
        integral,err=quad(lambda u:u**(2*q)/math.sinh(u) if u<700 else 0,
                          0,100,epsabs=1e-10,limit=400)
        k_integral=2*integral/(gamma(q)*math.pi**(2*q))
        k_formula=p2_negative_moment(q)
        assert abs(k_integral-k_formula)<max(1e-8,20*err)
        kappa_rows.append(dict(q=q,mellin_integral=k_integral,closed_form=k_formula))
    assert abs(p2_negative_moment(.5)-math.sqrt(math.pi)/2)<1e-12
    assert abs(p2_negative_moment(1)-7*zeta(3)/math.pi**2)<1e-12
    # Monte Carlo finite-prefix approximation, with omitted tail explicitly
    # replaced by its expectation. Not an exact sample of the infinite lifetime.
    count=40000;J=2000
    S=np.zeros(count)
    for first in range(1,J+1,100):
        j=np.arange(first,min(first+100,J+1),dtype=float)
        S+=(rng.exponential(size=(count,len(j)))/j**2).sum(axis=1)
    S+=float(zeta(2,J+1))
    rows=[]
    for q in [.5,1,2]:
        k=p2_negative_moment(q)
        for t in [.01,.05,.2,1.0]:
            values=np.minimum(1,(t/S)**q)
            F=float(values.mean());se=float(values.std(ddof=1)/math.sqrt(count))
            lower=.5*(t/(2*zeta(2)))**q
            upper=k*t**q
            assert F+8*se>=lower
            assert F-8*se<=upper+1e-7
            rows.append(dict(q=q,t=t,approximate_cdf=F,mc_se=se,
                             analytic_lower=float(lower),analytic_upper=float(upper)))
    return dict(kappa_p2=kappa_rows,cdf_sanity=rows,
                mc_method=f'{count} samples, {J} clocks plus mean omitted tail',
                omitted_tail_mean=float(zeta(2,J+1)),
                omitted_tail_standard_deviation=math.sqrt(float(zeta(4,J+1))))


def residual_checks(rng):
    count=0;naive_failures=0
    for a in [1,3]:
        for p in [1.01,1.5,2,5]:
            for m in [1,2,3,10]:
                for n in [2,5,100]:
                    M=m*(n-1)
                    E=rng.exponential(size=M+1000)
                    rates=np.arange(a,a+len(E),dtype=float)**p
                    for D in [0,M//2,M]:
                        elapsed=.7*E[D]/rates[D]
                        true_remaining=float((E[D:]/rates[D:]).sum())-elapsed
                        lower=float((E[M+1:]/rates[M+1:]).sum())
                        assert true_remaining>=lower-1e-12
                        full_unspent=float((E[D:]/rates[D:]).sum())
                        assert true_remaining<full_unspent
                        naive_failures+=1;count+=1
    # Exact finite binomial/geometric identity underlying record counting.
    A=[Q(1,4),Q(1,3),Q(1,5)];b=[Q(1,9),Q(1,16),Q(1,25)]
    d=[x/(1-y) for x,y in zip(b,A)]
    lhs=sum((math.prod(d[i] for i in subset) for size in range(1,4)
             for subset in itertools.combinations(range(3),size)),Q(0))
    rhs=math.prod(1+x for x in d)-1
    assert lhs==rhs
    assert float(rhs)<=math.expm1(float(sum(d)))
    return dict(residual_inequalities=count,naive_unspent_tail_counterexamples=naive_failures,
                finite_record_product_exact=str(rhs))


def pruning_checks():
    """Two event schedulers use the same address-keyed primitive environment.

    One stores personal hit times in a heap. The other recomputes every full
    ancestral birth time and personal prefix and selects the smallest next
    event by a linear scan. Suppressed nodes' marks never enter either race.
    """
    def uniform(key):
        raw=hashlib.sha256(repr(key).encode()).digest()
        return (int.from_bytes(raw[:8],'big')+.5)/2**64
    def weight(u,q): return uniform(('W',u))**(-1/q)
    def increment(u,j,p,q,a):
        return -math.log(uniform(('Z',u,j)))/(weight(u,q)*(j+a-1)**p)
    rows=[]
    for m,p,q,a in itertools.product([1,2,3,7],[1.2,2,3],[.4,1,3],[1,3]):
        births={():0.};degrees={():0};active=[()]
        heap=[(increment((),1,p,q,a),())]
        event_count=140
        previous=0.
        suppressed=0
        for event in range(1,event_count+1):
            time,u=heapq.heappop(heap)
            candidates=[]
            for v in active:
                d=degrees[v]
                prefix=math.fsum(increment(v,j,p,q,a) for j in range(1,d+2))
                candidates.append((births[v]+prefix,v))
            scan_time,scan_u=min(candidates)
            assert scan_u==u
            assert math.isclose(time,scan_time,rel_tol=2e-12,abs_tol=2e-12)
            assert time>previous
            previous=time
            degrees[u]+=1;j=degrees[u]
            heapq.heappush(heap,(time+increment(u,j+1,p,q,a),u))
            child=u+(j,)
            if event%m==0:
                births[child]=time;degrees[child]=0;active.append(child)
                # Recompute potential B(child) from its ancestral address.
                potential=0.
                for depth,entry in enumerate(child):
                    parent=child[:depth]
                    potential+=math.fsum(increment(parent,i,p,q,a)
                                         for i in range(1,entry+1))
                assert math.isclose(potential,time,rel_tol=2e-12,abs_tol=2e-12)
                heapq.heappush(heap,(time+increment(child,1,p,q,a),child))
            else:suppressed+=1
        assert len(active)==1+event_count//m
        assert sum(degrees.values())==event_count
        rows.append(dict(m=m,p=p,q=q,offset=a,endpoint_events=event_count,
                         retained=len(active),suppressed=suppressed))
    # Explicit numerical checks of the Laplace choice in the moderate-tree proof.
    moderate=[]
    for K,q,a in itertools.product([1,2,4],[.3,1,3],[1,3]):
        delta=min(q,1)/2
        lam=a**2*(2*K*q/(q-delta))**(1/delta)
        phi,err=quad(lambda z:1/(1+lam*z**(1/q)/a**2),0,1,
                     epsabs=1e-12,limit=400)
        assert K*phi<=.5+10*err
        moderate.append(dict(K=K,q=q,offset=a,p=2,lambda_value=lam,
                             K_phi=K*phi,upper=.5))
    return dict(coupled_environments=rows,moderate_laplace_choices=moderate,
                total_coupled_endpoint_events=sum(r['endpoint_events'] for r in rows))


class Fenwick:
    def __init__(self,n): self.n=n;self.tree=np.zeros(n+1);self.total=0.
    def add(self,i,x):
        self.total+=x;i+=1
        while i<=self.n:self.tree[i]+=x;i+=i&-i
    def choose(self,x):
        idx=0;bit=1<<(self.n.bit_length()-1)
        while bit:
            nxt=idx+bit
            if nxt<=self.n and self.tree[nxt]<=x:x-=self.tree[nxt];idx=nxt
            bit>>=1
        assert idx<self.n
        return idx


def direct(n,m,p,q,rng,fitness=None):
    W=(1-rng.random(n))**(-1/q) if fitness is None else fitness
    d=np.zeros(n,dtype=int);weights=W.copy();f=Fenwick(n);f.add(0,W[0])
    leaders=[];old_leader=0;maxd=0
    for vertex in range(1,n):
        for _ in range(m):
            v=f.choose(rng.random()*f.total)
            assert v<vertex
            d[v]+=1
            new=W[v]*(d[v]+1.)**p
            f.add(v,new-weights[v]);weights[v]=new
            if d[v]>maxd:maxd=int(d[v]);old_leader=int(v)
        f.add(vertex,W[vertex]);leaders.append(old_leader)
    return d,leaders


def clock_process(n,m,p,q,rng,fitness=None,trace=False):
    W=(1-rng.random(n))**(-1/q) if fitness is None else fitness
    d=np.zeros(n,dtype=int);heap=[(rng.exponential()/W[0],0)]
    t=0.;nextv=1;endpoints=[]
    for event in range(1,m*(n-1)+1):
        newt,v=heapq.heappop(heap)
        assert newt>t or event==1
        t=newt;d[v]+=1;endpoints.append(v)
        heapq.heappush(heap,(t+rng.exponential()/(W[v]*(d[v]+1.)**p),v))
        if event%m==0:
            heapq.heappush(heap,(t+rng.exponential()/W[nextv],nextv));nextv+=1
    return (d,endpoints) if trace else d


def simulator_checks(rng):
    trials=12000;exact={'11':Q(72,85),'12':Q(9,170),'21':Q(9,130),'22':Q(2,65)}
    counts={k:0 for k in exact}
    for _ in range(trials):
        _,seq=clock_process(3,2,2,1,rng,fitness=np.ones(3),trace=True)
        counts[''.join(str(x+1) for x in seq[2:])]+=1
    for k,prob in exact.items():
        expected=float(prob);observed=counts[k]/trials
        se=math.sqrt(expected*(1-expected)/trials)
        assert abs(observed-expected)<6*se+.001
    # Two separately implemented samplers compared at a larger finite state.
    compares=[]
    for m,p,q in [(1,2,1),(2,2,1),(3,1.5,2)]:
        reps=1500;n=18
        a=np.array([direct(n,m,p,q,rng)[0][0] for _ in range(reps)])
        b=np.array([clock_process(n,m,p,q,rng)[0] for _ in range(reps)])
        se=math.sqrt(float(a.var(ddof=1)+b.var(ddof=1))/reps)
        assert abs(a.mean()-b.mean())<6*se
        compares.append(dict(m=m,p=p,q=q,trials_each=reps,direct_root_mean=float(a.mean()),
                             clock_root_mean=float(b.mean()),difference_se=se))
    rows=[]
    for m in [1,2,3]:
        for p,q in [(2,.6),(2,1),(2,2),(1.5,3),(3,.6)]:
            for repeat in range(3):
                n=10000;d,leaders=direct(n,m,p,q,rng)
                assert int(d.sum())==m*(n-1)
                assert len(leaders)==n-1
                changes=sum(x!=y for x,y in zip(leaders,leaders[1:]))
                rows.append(dict(m=m,p=p,q=q,theta=(p-1)*q,n=n,repeat=repeat,
                                 max_degree=int(d.max()),max_endpoint_share=float(d.max()/d.sum()),
                                 final_leader=leaders[-1]+1,leader_changes=changes))
    return dict(exact_case_trials=trials,exact_case_clock_counts=counts,
                sampler_comparisons=compares,finite_simulations=rows,
                warning='Finite simulations are descriptive and do not verify a phase transition.')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',default='checks/results.json')
    parser.add_argument('--seed',type=int,default=2830406)
    args=parser.parse_args();rng=np.random.default_rng(args.seed)
    out={'seed':args.seed,'claims':'All assertions must pass; Monte Carlo is labelled.'}
    for name,func in [('exact_kernel',exact_kernel),('analytic_bounds',analytic_bound_checks),
                      ('independence_audit',lambda:independence_audit(rng)),
                      ('lifetimes',lambda:lifetime_checks(rng)),
                      ('residuals',lambda:residual_checks(rng)),
                      ('pruning_coupling',pruning_checks),
                      ('simulations',lambda:simulator_checks(rng))]:
        print('Checking '+name,flush=True);out[name]=func()
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out,indent=2)+'\n')
    out['all_assertions_passed']=True
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out,indent=2)+'\n')
    print('All checks passed. '+args.output,flush=True)

if __name__=='__main__':main()
