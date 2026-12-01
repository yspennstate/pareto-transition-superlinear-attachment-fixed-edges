#!/usr/bin/env python3
"""Independent this paper referee checks; never imports or executes this paper code.

Run: python3 independent_audit.py > independent_audit.txt
Dependencies: Python 3, numpy, scipy, mpmath. All writes stay in this directory.
The numerical checks can falsify finite claims, but cannot prove an a.s. limit.
"""
import argparse
from collections import defaultdict
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path
import platform
import sys
import time

import mpmath as mp
import numpy as np
from scipy.integrate import quad
from scipy.special import zeta

HERE = Path(__file__).resolve().parent
SLUG = 'independent_audit_pareto_transition'


def emit(tag, **fields):
    print(tag, json.dumps(fields, sort_keys=True), flush=True)


def inventory():
    return {}


def exact_kernel():
    # Recursive probability tree, not this paper's loop over prescribed strings.
    def leaves(state, remaining, prefix=(), probability=Fraction(1)):
        if not remaining:
            return {prefix: probability}
        rates = [Fraction((d + 1)**2) for d in state]
        result = {}
        for v, rate in enumerate(rates):
            new = list(state)
            new[v] += 1
            result.update(leaves(new, remaining-1, prefix+(v+1,),
                                 probability*rate/sum(rates)))
        return result
    result = leaves([2, 0], 2)
    expected = {(1, 1): Fraction(72, 85), (1, 2): Fraction(9, 170),
                (2, 1): Fraction(9, 130), (2, 2): Fraction(2, 65)}
    assert result == expected and sum(result.values()) == 1
    emit('EXACT_THIRD_VERTEX', probabilities={str(k): str(v) for k, v in result.items()},
         frozen_11='81/100', no_replacement_11='0', total_degree_first_root='1/2')
    for m in [2, 3, 4]:
        row = leaves([m, 0], m)
        assert sum(row.values()) == 1 and len(row) == 2**m
        emit('EXACT_BATCH', m=m, outcomes=len(row),
             all_root=str(row[(1,)*m]), all_nonroot=str(row[(2,)*m]))


def moment_formula(q):
    return (4*mp.gamma(2*q+1)*(1-mp.power(2, -(2*q+1)))*mp.zeta(2*q+1)
            /(mp.gamma(q)*mp.pi**(2*q)))


def negative_moments():
    mp.mp.dps = 45
    # Mellin integration with a nonsingular change of variable on (0,1).
    # u=t^(1/(2q)) cancels u^(2q-1) at zero, crucial for q near zero.
    for qs in ['0.01', '0.1', '0.5', '0.999999', '1', '1.000001', '2', '7.5', '12']:
        q = mp.mpf(qs)
        def small(t):
            if t == 0:
                return 1/(2*q)
            u = t**(1/(2*q))
            return u/(2*q*mp.sinh(u))
        integral = mp.quad(small, [0, .1, .5, 1])
        integral += mp.quad(lambda u: u**(2*q)/mp.sinh(u), [1, 5, 20, 80, mp.inf])
        numeric = 2*integral/(mp.gamma(q)*mp.pi**(2*q))
        closed = moment_formula(q)
        relative = abs(numeric/closed - 1)
        assert relative < mp.mpf('1e-30'), (q, relative)
        emit('P2_MELLIN', q=qs, integral=mp.nstr(numeric, 32),
             formula=mp.nstr(closed, 32), relative_error=mp.nstr(relative, 5))
    # Independent finite-product enclosures: L_N(x)e^(-x E tail) <= L(x) <= L_N(x).
    # These use only finite exponential products, no sinh product in integrands.
    for q in [.5, 1., 2., 4.]:
        N = 1024
        j2 = np.arange(1, N+1, dtype=float)**2
        mu = float(zeta(2, N+1))
        def integrand(t, lower):
            if t == 0:
                return 0.
            x = t/(1-t)
            logv = ((q-1)*math.log(x) - float(np.log1p(x/j2).sum())
                    - (x*mu if lower else 0.) - 2*math.log1p(-t))
            return math.exp(logv)/math.gamma(q)
        lo, elo = quad(lambda t: integrand(t, True), 0, 1, epsabs=2e-10, limit=400)
        hi, ehi = quad(lambda t: integrand(t, False), 0, 1, epsabs=2e-10, limit=400)
        exact = float(moment_formula(mp.mpf(q)))
        assert lo-5*elo <= exact <= hi+5*ehi
        emit('FINITE_PRODUCT_ENCLOSURE', q=q, clocks=N, lower=lo,
             formula=exact, upper=hi, quadrature_error=max(elo, ehi))


def segments(address):
    # Split by first occurrence of a new largest entry.
    cuts = [0]
    for i in range(1, len(address)):
        if address[i] > max(address[:i]):
            cuts.append(i)
    return [(a, b, address[a]) for a, b in zip(cuts, cuts[1:]+[len(address)])]


def segment_primitives(address):
    ans = []
    # Infinite tails are represented symbolically by (vertex, cutoff).
    for start, end, n in segments(address):
        fit = set()
        clocks = defaultdict(set)
        for depth in range(start+1, end+1):
            v = address[:depth]
            fit.add(v)
            upto = n if depth == end else address[depth]
            clocks[v].update(range(1, upto+1))
        ans.append((fit, clocks, address[:start], n))
    return ans


def independence_and_inclusion(rng):
    count = 0
    for length in range(1, 8):
        for address in itertools.product(range(1, 6), repeat=length):
            ps = segment_primitives(address)
            for (wa, za, va, na), (wb, zb, vb, nb) in itertools.combinations(ps, 2):
                assert not wa & wb
                for v in za.keys() & zb.keys():
                    assert not za[v] & zb[v]
                assert va != vb
                assert not any(j > nb for j in za.get(vb, ()))
                assert not any(j > na for j in zb.get(va, ()))
            count += 1
    # Explicit attack: retaining the fitness in the right tail breaks independence.
    ps = segment_primitives((2, 3))
    assert (ps[0][0] | {ps[0][2]}) & (ps[1][0] | {ps[1][2]}) == {(2,)}
    hits = 0
    for _ in range(18000):
        h = int(rng.integers(1, 10))
        addr = tuple(map(int, rng.integers(1, 10, h)))
        p = float(rng.choice([1.05, 1.5, 2, 3, 6]))
        q = float(rng.choice([.25, .5, 1, 2, 20]))
        # Positive finite arrays test a deterministic implication; no infinite-tail inference.
        z = rng.exponential(size=(h+1, 150))
        w = np.exp(rng.exponential(size=h+1)/q)
        increments = z/(w[:, None]*np.arange(1, 151, dtype=float)**p)
        partial = np.cumsum(increments, axis=1)
        birth = np.zeros(h+1)
        for depth, entry in enumerate(addr):
            birth[depth+1] = birth[depth]+partial[depth, entry-1]
        sigma = birth+partial[:, -1]
        if sigma[-1] < min(sigma[:-1]):
            hits += 1
            for start, end, n in segments(addr):
                lhs = birth[end]-birth[start+1]+partial[end, n-1]
                rhs = float((z[start, n:]/np.arange(n+1, 151, dtype=float)**p).sum())
                assert lhs <= rhs + 1e-11
    assert hits > 100
    emit('SEGMENT_AUDIT', exhaustive_addresses=count, maximum_length=7,
         entries='1..5', sampled_environments=18000, sampled_records=hits,
         weighted_rhs_counterexample='shared W_(2) for address (2,3)',
         infinite_tails='symbolic cutoffs; no finite truncation of independence check')


def potential_coupling(rng):
    # First scheduler uses incrementally advanced deadlines; second reconstructs
    # potential B(u)+P_(d+1)(u) from raw primitives and selects by a linear scan.
    import heapq
    environments = events = 0
    for m, p, theta in itertools.product([2, 3, 4], [1.1, 1.5, 2, 3], [.999, 1., 1.001]):
        q = theta/(p-1)
        marks = {}
        waits = {}
        def fitness(v):
            if v not in marks:
                marks[v] = math.exp(rng.exponential()/q)
            return marks[v]
        def inc(v, j):
            if (v, j) not in waits:
                waits[v, j] = rng.exponential()/(fitness(v)*j**p)
            return waits[v, j]
        def prefix(v, j):
            return math.fsum(inc(v, k) for k in range(1, j+1))
        def potential_birth(v):
            return math.fsum(prefix(v[:i], j) for i, j in enumerate(v))
        heap = [(inc((), 1), ())]
        degree = {(): 0}
        previous = 0.
        for event in range(1, 121):
            deadline, v = heapq.heappop(heap)
            scan_t, scan_v = min((potential_birth(u)+prefix(u, d+1), u)
                                for u, d in degree.items())
            assert v == scan_v
            assert abs(deadline-scan_t) <= 3e-12*max(1, abs(deadline))
            assert deadline > previous
            previous = deadline
            degree[v] += 1
            heapq.heappush(heap, (deadline+inc(v, degree[v]+1), v))
            if event % m == 0:
                child = v+(degree[v],)
                assert child not in degree
                assert abs(potential_birth(child)-deadline) < 3e-12*max(1, abs(deadline))
                degree[child] = 0
                heapq.heappush(heap, (deadline+inc(child, 1), child))
            assert len(degree) == 1+event//m
            assert sum(degree.values()) == event
        environments += 1
        events += event
    emit('POTENTIAL_COUPLING', environments=environments, events=events,
         m=[2, 3, 4], theta=[.999, 1, 1.001])


def finite_exact_distribution(m, fitness):
    distribution = {(0,)*len(fitness): Fraction(1)}
    for n in range(1, len(fitness)):
        for _ in range(m):
            new = defaultdict(Fraction)
            for state, mass in distribution.items():
                rates = [fitness[v]*(state[v]+1)**2 for v in range(n)]
                total = sum(rates)
                for v in range(n):
                    s = list(state)
                    s[v] += 1
                    new[tuple(s)] += mass*Fraction(rates[v], total)
            distribution = new
    assert sum(distribution.values()) == 1
    return distribution


def race_vs_exact(rng):
    for m in [2, 3, 4]:
        w = np.array([2, 5, 3, 7], dtype=float)
        law = finite_exact_distribution(m, list(map(int, w)))
        mean = sum(float(v)*s[0] for s, v in law.items())
        variance = sum(float(v)*(s[0]-mean)**2 for s, v in law.items())
        reps = 14000
        roots = np.empty(reps)
        for trial in range(reps):
            d = np.zeros(4, dtype=int)
            for n in range(1, 4):
                for _ in range(m):
                    # Redraw ALL residual exponential clocks after every endpoint.
                    # This tests the race law independently of the persistent scheduler.
                    clocks = rng.exponential(size=n)/(w[:n]*(d[:n]+1)**2)
                    d[int(clocks.argmin())] += 1
            roots[trial] = d[0]
        zscore = abs(float(roots.mean())-mean)/math.sqrt(variance/reps)
        assert zscore < 6
        emit('RACE_VS_EXACT_MASTER_EQUATION', m=m, states=len(law), trials=reps,
             exact_root_mean=mean, observed_root_mean=float(roots.mean()), zscore=zscore)


class SumTree:
    """Bottom-up replacement sums, independent of the submission's Fenwick code."""
    def __init__(self, n):
        self.base = 1 << (n-1).bit_length()
        self.data = np.zeros(2*self.base, dtype=np.longdouble)

    def set(self, v, value):
        i = v+self.base
        self.data[i] = value
        while i > 1:
            i //= 2
            self.data[i] = self.data[2*i]+self.data[2*i+1]

    def draw(self, uniform):
        x = np.longdouble(uniform)*self.data[1]
        i = 1
        while i < self.base:
            i *= 2
            if x >= self.data[i]:
                x -= self.data[i]
                i += 1
        return i-self.base


def boundary_process_stress(rng, nmax, repeats):
    runs = 0
    for m, p, theta, rep in itertools.product(
            [2, 3, 4], [1.1, 1.5, 2., 3.], [.98, 1., 1.02], range(repeats)):
        q = theta/(p-1)
        w = np.exp(rng.exponential(size=nmax).astype(np.longdouble)/q)
        d = np.zeros(nmax, dtype=int)
        tree = SumTree(nmax)
        tree.set(0, w[0])
        checkpoints = []
        last_leader = 0
        changes = 0
        max_degree = 0
        for vertex in range(1, nmax):
            for _ in range(m):
                v = tree.draw(rng.random())
                assert 0 <= v < vertex
                d[v] += 1
                tree.set(v, w[v]*np.longdouble(d[v]+1)**p)
                # Keep an actual current maximizer, with old leader winning ties.
                if d[v] > max_degree:
                    if v != last_leader:
                        changes += 1
                    last_leader = v
                    max_degree = int(d[v])
            tree.set(vertex, w[vertex])
            if vertex+1 in [256, 1024, nmax]:
                assert int(d.sum()) == m*vertex
                assert d[last_leader] == d.max()
                assert math.isclose(float(tree.data[1]),
                                    float(np.sum(w[:vertex+1]*(d[:vertex+1]+1)**p,
                                                 dtype=np.longdouble)), rel_tol=3e-14)
                checkpoints.append(dict(n=vertex+1, root_degree=int(d[0]),
                                        max_degree=max_degree, leader=last_leader+1,
                                        max_share=max_degree/(m*vertex), changes=changes))
        emit('BOUNDARY_PROCESS', m=m, p=p, q=q, theta=theta, repeat=rep,
             checkpoints=checkpoints)
        runs += 1
    emit('BOUNDARY_PROCESS_TOTAL', runs=runs, nmax=nmax,
         warning='Finite persistence, even at theta<=1, is not an a.s. counterexample.')


def analytic_boundary_stress():
    # At p=2 the critical challenger constant is kappa/(2m W_v) using
    # the paper's conservative half-asymptotic tail lower bound.
    kappa = float(moment_formula(mp.mpf(1)))
    for m, w in itertools.product([2, 3, 4], [1., 100., 1e6]):
        coefficient = kappa/(2*m*w)
        emit('CRITICAL_HARMONIC_SCALE', m=m, hypothetical_hub_fitness=w,
             coefficient=coefficient, asymptotic_challengers_by_1e6=coefficient*math.log(1e6),
             log10_N_for_asymptotic_mean_one=1/(coefficient*math.log(10)))
    # Tail means and relative variances, including p close to 1.
    for p in [1.01, 1.1, 1.5, 2., 3., 10.]:
        for n in [10, 1000, 1000000]:
            mu = float(zeta(p, n+1))
            asymptotic = n**(1-p)/(p-1)
            assert mu <= asymptotic*(1+1e-12)
            emit('TAIL_LAW', p=p, n=n, mean_over_asymptotic=mu/asymptotic,
                 variance_over_mean_squared=float(zeta(2*p, n+1))/mu**2)
    # Existence of s is the decisive strict step. At criticality it is impossible.
    for p in [1.01, 1.1, 1.5, 2., 3., 10.]:
        for theta in [1+1e-6, 1.001, 1.02]:
            q = theta/(p-1)
            s = (q+1/(p-1))/2
            assert 1/(p-1) < s < q and (p-1)*s > 1
            emit('STRICT_SUMMABILITY', p=p, theta=theta, s=s, exponent=(p-1)*s)
    for q in [.999, 1., 1.001]:
        partial = float(np.sum(np.arange(1, 1000001, dtype=float)**(-q)))
        emit('CHALLENGER_SERIES_P2', q=q, n=1000000, partial_sum=partial,
             infinite_series='diverges' if q <= 1 else 'converges')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=20261201283)
    parser.add_argument('--nmax', type=int, default=4096)
    parser.add_argument('--repeats', type=int, default=2)
    args = parser.parse_args()
    assert args.nmax >= 1024 and args.repeats >= 1
    start = time.monotonic()
    rng = np.random.default_rng(args.seed)
    emit('AUDIT', slug=SLUG, seed=args.seed, python=sys.version.split()[0],
         numpy=np.__version__, platform=platform.platform(),
         longdouble_bits=np.finfo(np.longdouble).nmant,
         independence='No this paper code imported or executed')
    snapshot = inventory()
    exact_kernel()
    negative_moments()
    independence_and_inclusion(rng)
    potential_coupling(rng)
    race_vs_exact(rng)
    analytic_boundary_stress()
    boundary_process_stress(rng, args.nmax, args.repeats)
    for path, digest in snapshot.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    emit('ALL_CHECKS_PASSED', seconds=round(time.monotonic()-start, 3),
         input_hashes_unchanged=True,
         scope='Finite and analytic checks support the separate written proof audit.')


if __name__ == '__main__':
    main()
