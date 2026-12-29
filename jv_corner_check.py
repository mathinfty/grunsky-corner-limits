"""Numerical verification of the two corner limits and the relative cutoffs.

Run with Python 3, NumPy, SciPy.  All computations are deterministic in
double precision. The manuscript proves the analytic estimates.
"""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.linalg import cholesky, solve
from scipy.special import roots_legendre


def regular_polygon(m, size):
    """Direct power-series calculation, no asymptotic kernels used here.

    The map of exterior derivative (1-z^{-m})^{2/m} has vertices of
    identical exterior angle pi*(1+2/m). With x,y the reciprocal variables
    set P = sum_q a_q sum_{1<=l<mq} x^l y^(mq-l). The coefficient table G of
    -log(1-P) satisfies (1-P) Euler(G) = Euler(P).
    """
    beta = 2.0/m
    coeff, b = [0.0], 1.0
    prefixes = [None]
    grunsky = np.zeros((size, size))
    for q in range(1, 2*size//m + 1):
        total = m*q
        b *= (q-1-beta)/q
        coeff.append(b/(1-total))
        # Only the first half of an antidiagonal is independent.
        k = np.arange(1, total//2+1)
        current = np.full(k.size, coeff[q])
        for j in range(1, q):
            prev = prefixes[q-j]
            start = np.maximum(0, k-j*m)
            end = np.minimum(k-1, (q-j)*m-1)
            current += coeff[j]*(q-j)/q * (prev[end]-prev[start])
        line = np.r_[current, current[-2::-1] if total%2 == 0 else current[::-1]]
        prefixes.append(np.r_[0, np.cumsum(line)])
        assert abs(total*line.sum()-2) < 2e-11
        k = np.arange(max(1, total-size), min(total, size+1))
        grunsky[k-1,total-k-1] = np.sqrt(k*(total-k))*line[k-1]
    assert np.max(np.abs(grunsky-grunsky.T)) < 1e-15
    indices = np.arange(1, size+1)
    d = np.where(indices % m == 0, 2/np.sqrt(indices), 0.0)
    return grunsky, d


def logdet_pos(matrix):
    return 2.0*np.log(np.diag(cholesky(matrix, lower=True))).sum()


def polygon_data(m, table, d, n):
    """Two-sided hard cutoff, smooth cutoff, and one-sided hard cutoff.

    Smooth cutoff is stopped at 10*n. The single-sided quantity is also
    reported at inner stops 5*n and 10*n to expose truncation sensitivity.
    """
    size = 10*n
    k = np.arange(1, size+1)
    f = np.exp(-k/n)
    aux = np.zeros(4)
    for rem in range(m):
        ii = np.flatnonzero(k%m == rem)
        jj = np.flatnonzero(k%m == (-rem)%m)
        block = table[np.ix_(ii,jj)]
        times = [block[ii<n,:][:,jj<bound] for bound in (n, 5*n, 10*n)]
        times.append(block*f[ii,None]*f[None,jj])
        for pos, x in enumerate(times):
            aux[pos] -= logdet_pos(np.eye(x.shape[0])-x@x.T)
        if rem == 0:
            v = d[ii]*f[ii]
            sf = np.dot(v,solve(np.eye(v.size)+times[-1], v, assume_a='pos'))
            v = d[ii[ii<n]]
            hf = np.dot(v,solve(np.eye(v.size)+times[0], v, assume_a='pos'))
    alpha, gamma = 1-2/m, 1+2/m
    glog = m*(alpha+1/alpha-2)/6
    flog = m*(gamma+1/gamma-2)
    return np.r_[aux-glog*np.log(n), [hf-flog*np.log(n), sf-flog*np.log(n)]]


def continuum(m, nside=18, q=12):
    """Independent Fredholm determinant checks in logarithmic x.

    Work on [-nside,nside] with panel length 1 and a panel edge at zero.
    Truncating on the left changes each absolute quantity, but the spurious
    left boundary cancels in the differences tested here.
    """
    beta, gamma = 2/m, 1+2/m
    x, w = roots_legendre(q)
    y = np.concatenate([j+(1+x)/2 for j in range(-nside, nside)])
    h = np.sqrt(np.tile(w/2, 2*nside))
    c = -gamma*np.sin(np.pi*gamma)/(2*np.pi)
    kernel = c * np.outer(h,h) / (np.cosh(gamma*(y[:,None]-y[None,:])) -
                                    np.cos(np.pi*gamma))
    p = np.array(y <= 0, dtype=float)
    f = np.exp(-np.exp(y))
    eye = np.eye(y.size)

    def det(a,b):
        tmp = a[:,None] * kernel * b[None,:]
        return -logdet_pos(eye - tmp@tmp.T)

    def fp(a):
        v = beta*a*h
        return np.dot(v, solve(eye+kernel*np.outer(a,a), v, assume_a='pos'))

    def reduced(a):
        gamma_a = beta/gamma
        front = kernel@((1-a*a)*h)
        v = gamma_a*a*front
        coefficient = beta*gamma_a*np.dot(a*a-p, h*h)
        scalar = gamma_a**2*np.dot(a*a*h,front)
        return coefficient+scalar+np.dot(v, solve(eye+kernel*np.outer(a,a), v, assume_a='pos'))
    gs = det(f,f)
    return m*np.array([gs-det(p,p),gs-det(p,np.ones_like(p)),fp(f)-fp(p),reduced(f)-reduced(p)])


def main():
    for m in (4, 6):
        ns = (24,48,96,144)
        table, d = regular_polygon(m, 10*max(ns))
        front = continuum(m)
        coarse = continuum(m, nside=15, q=10)
        assert np.max(abs(front-coarse)) < 5e-6
        assert abs(front[2]-front[3]) < 1e-6
        print("regular polygon, sides", m)
        print("continuum shifts, determinant smooth - hard on both sides,")
        print("smooth - outer hard only, FP smooth - hard, same FP via residual")
        print(np.array2string(front,precision=10))
        print("n    both hard    hard 5n     hard 10n    smooth       FP hard      FP smooth")
        for n in ns:
            values = polygon_data(m, table, d, n)
            print(f"{n:3d}  "+" ".join(f"{z:11.7f}" for z in values))
        gaps = np.array([values[3]-values[0],values[3]-values[2],values[5]-values[4]])
        print("final-size discrepancy with continuum", np.array2string(gaps-front[:3],precision=9))
        print("one-sided tail change from 5n to 10n", f"{values[2]-values[1]:.9f}")
        assert np.max(abs(gaps-front[:3])) < 0.03


if __name__ == "__main__":
    main()
