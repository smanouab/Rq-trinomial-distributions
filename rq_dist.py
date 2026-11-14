"""
rq_dist.py -- R_q-deformed binomial / trinomial distributions (first and second kind),
negative R_q-binomial / trinomial distributions, simulation and estimation.

Companion code of the paper
  "R_q-trinomial distributions: correct normalisation, factorial moments,
   parameter estimation and simulation"  (F. Melong, S. M. Manou-Abi).

Conventions
-----------
* R is a meromorphic function with R(1)=0 ; the R_q-number is [x]_R = R(q^x).
* Examples:  R_qnum  : R(z) = (1-z)/(1-q)            -> usual q-numbers (admissible)
             R_odz   : R(z) = (1-z)/(1-(a/q) z)       -> [n] = (1-q^n)/(1-a q^{n-1})
             R_sym   : R(z) = (z-1/z)/(q-1/q)         -> symmetric q-numbers
* R is *admissible* (Cauchy-admissible) iff [n]_R = [1]_R [n]_q for every n; then all
  R_q-binomial coefficients coincide with the Gaussian ones and the classical
  q-Cauchy / q-Vandermonde identities hold.  Otherwise the probability functions
  must be normalised by the polynomials Z_n, W_n (or the series S_n) below.
"""
from __future__ import annotations
import numpy as np
from math import comb
from scipy.optimize import brentq

# ----------------------------------------------------------------------------
# 1. R_q-numbers
# ----------------------------------------------------------------------------
class RqNumbers:
    """R_q-calculus for a given R and q."""

    def __init__(self, R, q, name="R", admissible=False):
        self.R, self.q, self.name, self.admissible = R, q, name, admissible

    def num(self, x):
        """[x]_R = R(q^x)  (vectorised, x may be real)."""
        return self.R(np.power(self.q, np.asarray(x, dtype=float)))

    def factorial(self, n):
        n = int(n)
        return float(np.prod(self.num(np.arange(1, n + 1)))) if n > 0 else 1.0

    def binom(self, n, k):
        if k < 0 or k > n:
            return 0.0
        return self.factorial(n) / (self.factorial(k) * self.factorial(n - k))

    def binom_row(self, n):
        if not hasattr(self, "_rows"):
            self._rows = {}
        if n not in self._rows:
            self._rows[n] = np.array([self.binom(n, k) for k in range(n + 1)])
        return self._rows[n]

    def multinom(self, n, k1, k2):
        return self.binom(n, k1) * self.binom(n - k1, k2)

    def falling(self, x, m):
        """[x]_{m,R} = prod_{i=1}^m [x-i+1]_R  (vectorised in x)."""
        x = np.asarray(x, dtype=float)
        out = np.ones_like(x)
        for i in range(1, m + 1):
            out = out * self.num(x - i + 1)
        return out

    def __repr__(self):
        return f"RqNumbers({self.name}, q={self.q})"


def R_qnum(q):
    return RqNumbers(lambda z: (1 - z) / (1 - q), q, "q-numbers", admissible=True)


def R_odz(q, a):
    """Odzijewicz-type R(z)=(1-z)/(1-(a/q)z); requires 0 <= a < q < 1."""
    if not (0 <= a < q < 1):
        raise ValueError("need 0 <= a < q < 1")
    return RqNumbers(lambda z: (1 - z) / (1 - (a / q) * z), q, f"Odz(a={a})",
                     admissible=(a == 0))


def R_sym(q):
    return RqNumbers(lambda z: (z - 1 / z) / (q - 1 / q), q, "symmetric q-numbers")


def is_admissible(rq, nmax=12, tol=1e-12):
    """Numerical check of [n]_R = [1]_R [n]_q for n <= nmax."""
    q = rq.q
    n = np.arange(1, nmax + 1)
    return bool(np.allclose(rq.num(n), rq.num(1) * (1 - q ** n) / (1 - q), atol=tol, rtol=tol))


def qpoch(x, q, k):
    """(x;q)_k = prod_{i=0}^{k-1} (1 - x q^i)."""
    return float(np.prod(1 - x * q ** np.arange(k))) if k > 0 else 1.0


def alpha_from_t(t, q, a):
    """Inverse of t=[alpha]_R for R_odz:  q^alpha = q(1-t)/(q-a t)  (needs 0<t<1)."""
    return np.log(q * (1 - t) / (q - a * t)) / np.log(q)


# ----------------------------------------------------------------------------
# 2. Normalising functions
# ----------------------------------------------------------------------------
def Z_poly(rq, n, t):
    """R_q-Cauchy polynomial Z_n(t) = sum_k [n k]_R q^{C(k,2)} t^k."""
    k = np.arange(n + 1)
    return float(np.sum(rq.binom_row(n) * rq.q ** (k * (k - 1) / 2) * t ** k))


def W_poly(rq, n, b):
    """R_q-Gauss polynomial W_n(b) = sum_k [n k]_R b^k (b;q)_{n-k}  (=1 if admissible)."""
    return float(sum(rq.binom(n, k) * b ** k * qpoch(b, rq.q, n - k) for k in range(n + 1)))


def S_series(rq, n, b, kmax=4000):
    """R_q-negative binomial series S_n(b) = sum_k [n+k-1 k]_R b^k (truncated)."""
    k = np.arange(kmax)
    logc = np.array([_log_binom(rq, n + kk - 1, kk) for kk in k])
    return float(np.sum(np.exp(logc + k * np.log(b))))


def _log_binom(rq, n, k):
    if k == 0:
        return 0.0
    i = np.arange(1, k + 1)
    return float(np.sum(np.log(rq.num(n - k + i)) - np.log(rq.num(i))))


# ----------------------------------------------------------------------------
# 3. Probability functions
# ----------------------------------------------------------------------------
def pmf_binom1(rq, n, t):
    """R_q-binomial of the first kind: P(Y=y) = [n y]_R q^{C(y,2)} t^y / Z_n(t)."""
    y = np.arange(n + 1)
    w = rq.binom_row(n) * rq.q ** (y * (y - 1) / 2) * t ** y
    return w / w.sum()


def pmf_binom1_unnormalised(rq, n, t):
    """Formula of the original paper: denominator prod (1+t q^{i-1}) instead of Z_n(t)."""
    y = np.arange(n + 1)
    return rq.binom_row(n) * rq.q ** (y * (y - 1) / 2) * t ** y / np.prod(1 + t * rq.q ** np.arange(n))


def pmf_binom2(rq, n, b):
    """R_q-binomial of the second kind: P(X=x) = [n x]_R b^x (b;q)_{n-x} / W_n(b)."""
    w = np.array([rq.binom(n, x) * b ** x * qpoch(b, rq.q, n - x) for x in range(n + 1)])
    return w / w.sum()


def pmf_trinom1(rq, n, t1, t2):
    """Joint pmf matrix P[y1,y2] of the R_q-trinomial of the first kind (chain construction)."""
    P = np.zeros((n + 1, n + 1))
    p1 = pmf_binom1(rq, n, t1)
    for y1 in range(n + 1):
        P[y1, : n - y1 + 1] = p1[y1] * pmf_binom1(rq, n - y1, t2)
    return P


def pmf_trinom2(rq, n, b1, b2):
    P = np.zeros((n + 1, n + 1))
    p1 = pmf_binom2(rq, n, b1)
    for x1 in range(n + 1):
        P[x1, : n - x1 + 1] = p1[x1] * pmf_binom2(rq, n - x1, b2)
    return P


def pmf_nbinom2(rq, n, b, tmax=None, tol=1e-14):
    """Negative R_q-binomial of the second kind (power series in b), truncated at tmax."""
    if tmax is None:
        tmax = 50
        while True:
            k = np.arange(tmax)
            logw = np.array([_log_binom(rq, n + kk - 1, kk) for kk in k]) + k * np.log(b)
            w = np.exp(logw - logw.max())
            if w[-1] / w.sum() < tol:
                break
            tmax *= 2
    else:
        k = np.arange(tmax)
        logw = np.array([_log_binom(rq, n + kk - 1, kk) for kk in k]) + k * np.log(b)
        w = np.exp(logw - logw.max())
    return w / w.sum()


def pmf_nbinom1_p(p, lam, n, wmax=200):
    """Negative q-binomial of the first kind, written with p = 1/q in (0,1) and lam = 1/theta:
       P(W=w) = [n+w-1 w]_p lam^w p^{C(w,2)} / prod_{i=1}^{n+w} (1+lam p^{i-1})."""
    rp = R_qnum(p)
    w = np.arange(wmax)
    logP = np.array([_log_binom(rp, n + ww - 1, ww) for ww in w]) + w * np.log(lam) \
        + w * (w - 1) / 2 * np.log(p) - np.array([np.sum(np.log1p(lam * p ** np.arange(n + ww))) for ww in w])
    return np.exp(logP)


def pmf_ntrinom2(rq, n, b1, b2, vmax=80):
    """Negative R_q-trinomial of the 2nd kind: V2 ~ NB2(n,b2), V1|V2=v ~ NB2(n+v,b1). Matrix P[v1,v2]."""
    p2 = pmf_nbinom2(rq, n, b2, tmax=vmax)
    P = np.zeros((vmax, vmax))
    for v2 in range(vmax):
        P[:, v2] = p2[v2] * pmf_nbinom2(rq, n + v2, b1, tmax=vmax)
    return P


# ----------------------------------------------------------------------------
# 4. Exact moments
# ----------------------------------------------------------------------------
def fmoment_binom1_theory(rq, n, t, m):
    """Theorem: E[[Y]_{m,R}] = [n]_{m,R} t^m q^{C(m,2)} Z_{n-m}(q^m t)/Z_n(t)."""
    if m > n:
        return 0.0
    return float(rq.falling(n, m)) * t ** m * rq.q ** comb(m, 2) * Z_poly(rq, n - m, rq.q ** m * t) / Z_poly(rq, n, t)


def fmoment_binom2_theory(rq, n, b, m):
    """Theorem: E[[X]_{m,R}] = [n]_{m,R} b^m W_{n-m}(b)/W_n(b)."""
    if m > n:
        return 0.0
    return float(rq.falling(n, m)) * b ** m * W_poly(rq, n - m, b) / W_poly(rq, n, b)


def fmoment_from_pmf(rq, pmf, m, support=None):
    x = np.arange(len(pmf)) if support is None else support
    return float(np.sum(rq.falling(x, m) * pmf))


def cov_trinom1_q(q, n, t1, t2):
    """Corrected covariance (admissible case) Cov([Y1]_q,[Y2]_q) = -q^{n-1}[n]_q t1 t2 / ((1+t1)(1+t2)(1+t1 q^{n-1}))."""
    nq = (1 - q ** n) / (1 - q)
    return -q ** (n - 1) * nq * t1 * t2 / ((1 + t1) * (1 + t2) * (1 + t1 * q ** (n - 1)))


def cov_trinom1_paper(q, n, t1, t2):
    nq = (1 - q ** n) / (1 - q)
    return nq * t1 * t2 / ((1 + t1) * (1 + t2) * (1 + t1 * q ** (n - 1)))


# ----------------------------------------------------------------------------
# 5. Samplers
# ----------------------------------------------------------------------------
def sample_from_pmf(pmf, size, rng):
    """Inverse-transform sampling: Y = min{y : F(y) >= U}."""
    cdf = np.cumsum(pmf)
    cdf[-1] = 1.0
    return np.searchsorted(cdf, rng.random(size), side="left")


def sample_trinom(pmf1_fun, n, size, rng):
    """Generic chain sampler: Y1 ~ pmf1_fun(n,1); Y2|Y1=y ~ pmf1_fun(n-y,2)."""
    y1 = sample_from_pmf(pmf1_fun(n, 1), size, rng)
    y2 = np.zeros(size, dtype=int)
    for v in np.unique(y1):
        idx = np.where(y1 == v)[0]
        y2[idx] = sample_from_pmf(pmf1_fun(n - v, 2), idx.size, rng)
    return y1, y2


def sample_trinom1(rq, n, t1, t2, size, rng):
    return sample_trinom(lambda k, j: pmf_binom1(rq, k, t1 if j == 1 else t2), n, size, rng)


def sample_trinom2(rq, n, b1, b2, size, rng):
    return sample_trinom(lambda k, j: pmf_binom2(rq, k, b1 if j == 1 else b2), n, size, rng)


def sample_bernoulli_chain1(q, n, t1, t2, size, rng):
    """Stochastic model of the first kind (admissible case): n Bernoulli trials with
    chain-composite failures; odds of success of kind j at trial i: t_j q^{i-1}."""
    y1 = np.zeros(size, int)
    y2 = np.zeros(size, int)
    k2 = np.zeros(size, int)                         # number of trials already passed to kind 2
    for i in range(1, n + 1):
        p1 = t1 * q ** (i - 1) / (1 + t1 * q ** (i - 1))
        s1 = rng.random(size) < p1
        y1 += s1
        f = ~s1                                      # failure of kind 1 = a kind-2 trial
        k2 += f
        p2 = t2 * q ** (k2 - 1) / (1 + t2 * q ** (k2 - 1))
        y2 += f & (rng.random(size) < p2)
    return y1, y2


def sample_bernoulli_chain2(q, n, b, size, rng):
    """Second-kind mechanism (admissible case): success probability 1 - b q^{s},
    s = number of successes so far; X = number of failures in n trials."""
    s = np.zeros(size, int)
    x = np.zeros(size, int)
    for _ in range(n):
        succ = rng.random(size) < 1 - b * q ** s
        s += succ
        x += ~succ
    return x


# ----------------------------------------------------------------------------
# 6. Estimation -- first kind (generalised power series distribution in t)
# ----------------------------------------------------------------------------
def _mean_var_binom1(rq, n, t):
    p = pmf_binom1(rq, n, t)
    y = np.arange(n + 1)
    m = float(np.sum(y * p))
    return m, float(np.sum((y - m) ** 2 * p))


def mle_binom1(rq, n_list, y, lo=1e-8, hi=1e6):
    """MLE of t for observations y_i ~ Bin1_R(n_i, t) (n_i may vary, e.g. n - y1_i).
    Likelihood equation:  sum_i y_i = sum_i mu_{n_i}(t),  mu_n(t)=t Z_n'(t)/Z_n(t).
    Returns (t_hat, se) with se from the Fisher information sum_i Var_{n_i}(t)/t^2."""
    n_list = np.broadcast_to(np.asarray(n_list), np.shape(y))
    vals, counts = np.unique(n_list, return_counts=True)
    S = float(np.sum(y))
    Smax = float(np.sum(n_list))
    if S <= 0 or S >= Smax:
        return (np.nan, np.nan)
    f = lambda lt: sum(c * _mean_var_binom1(rq, k, np.exp(lt))[0] for k, c in zip(vals, counts)) - S
    lt = brentq(f, np.log(lo), np.log(hi), xtol=1e-12)
    t = np.exp(lt)
    info = sum(c * _mean_var_binom1(rq, k, t)[1] for k, c in zip(vals, counts)) / t ** 2
    return t, 1 / np.sqrt(info)


def mom_binom1_deformed(rq, n_list, y):
    """Deformed-moment estimator: solves sum_i E_t[[Y_i]_R] = sum_i [y_i]_R.
    Closed form in the admissible case: t = M/(sum[n_i]_R - M)."""
    n_list = np.broadcast_to(np.asarray(n_list), np.shape(y))
    M = float(np.sum(rq.num(y)))
    if rq.admissible:
        D = float(np.sum(rq.num(n_list))) - M
        return M / D if D > 0 and M > 0 else np.nan
    vals, counts = np.unique(n_list, return_counts=True)
    f = lambda lt: sum(c * fmoment_binom1_theory(rq, k, np.exp(lt), 1) for k, c in zip(vals, counts)) - M
    try:
        return np.exp(brentq(f, np.log(1e-8), np.log(1e6)))
    except ValueError:
        return np.nan


def estimator_original_paper(rq, n, y):
    """Estimator of the original version: ordinary mean plugged into [n] t/(1+t)."""
    mu = float(np.mean(y))
    return mu / (float(rq.num(n)) - mu)


# ----------------------------------------------------------------------------
# 7. Estimation -- second kind
# ----------------------------------------------------------------------------
def _poly_qpoch(q, k):
    """Coefficients (increasing powers) of (b;q)_k as a polynomial in b."""
    c = np.array([1.0])
    for i in range(k):
        c = np.convolve(c, [1.0, -q ** i])
    return c


def W_coeffs(rq, n):
    if not hasattr(rq, "_wc"):
        rq._wc = {}
    if n in rq._wc:
        return rq._wc[n]
    c = np.zeros(n + 1)
    for x in range(n + 1):
        pc = _poly_qpoch(rq.q, n - x) * rq.binom(n, x)
        c[x:x + len(pc)] += pc
    rq._wc[n] = c
    return c


def loglik_binom2(rq, n_list, x, b):
    """Log-likelihood (up to constants) for x_i ~ Bin2_R(n_i, b), vectorised in b."""
    b = np.atleast_1d(np.asarray(b, float))
    n_list = np.broadcast_to(np.asarray(n_list), np.shape(x))
    ll = np.sum(x) * np.log(b)
    pairs, cnt = np.unique(np.stack([n_list, x]), axis=1, return_counts=True)
    for (k, xi), c in zip(pairs.T, cnt):
        j = np.arange(k - xi)
        ll = ll + c * np.sum(np.log1p(-np.outer(b, rq.q ** j)), axis=1)
        if not rq.admissible:
            ll = ll - c * np.log(np.polyval(W_coeffs(rq, k)[::-1], b))
    return ll


def score_hess_binom2(rq, n_list, x, b):
    n_list = np.broadcast_to(np.asarray(n_list), np.shape(x))
    s = np.sum(x) / b
    h = -np.sum(x) / b ** 2
    pairs, cnt = np.unique(np.stack([n_list, x]), axis=1, return_counts=True)
    for (k, xi), c in zip(pairs.T, cnt):
        qj = rq.q ** np.arange(k - xi)
        s -= c * np.sum(qj / (1 - b * qj))
        h -= c * np.sum(qj ** 2 / (1 - b * qj) ** 2)
        if not rq.admissible:
            P = np.polynomial.Polynomial(W_coeffs(rq, k))
            W, W1, W2 = P(b), P.deriv(1)(b), P.deriv(2)(b)
            s -= c * W1 / W
            h -= c * (W2 / W - (W1 / W) ** 2)
    return s, h


def mle_binom2_newton(rq, n_list, x, b0=0.5, tol=1e-10, maxit=100):
    """Newton-Raphson for the MLE of b (with step halving and bisection safeguard)."""
    n_list = np.broadcast_to(np.asarray(n_list), np.shape(x))
    if np.sum(x) == 0:
        return 0.0, np.nan, 0
    if np.all(x == n_list):
        return 1.0, np.nan, 0
    b = b0
    for it in range(1, maxit + 1):
        s, h = score_hess_binom2(rq, n_list, x, b)
        if h >= 0:                                     # non-concave region: fall back
            break
        step = s / h
        bn = b - step
        while not (0 < bn < 1):
            step /= 2
            bn = b - step
        if abs(bn - b) < tol:
            b = bn
            _, h = score_hess_binom2(rq, n_list, x, b)
            return b, 1 / np.sqrt(-h), it
        b = bn
    f = lambda bb: score_hess_binom2(rq, n_list, x, bb)[0]
    b = brentq(f, 1e-9, 1 - 1e-9)
    _, h = score_hess_binom2(rq, n_list, x, b)
    return b, 1 / np.sqrt(-h) if h < 0 else np.nan, maxit


def mom_binom2_deformed(rq, n_list, x):
    """Deformed moment estimator.  Admissible case: b = sum [x_i]_q / sum [n_i]_q (unbiased)."""
    n_list = np.broadcast_to(np.asarray(n_list), np.shape(x))
    M = float(np.sum(rq.num(x)))
    if rq.admissible:
        return M / float(np.sum(rq.num(n_list)))
    vals, counts = np.unique(n_list, return_counts=True)
    f = lambda b: sum(c * fmoment_binom2_theory(rq, k, b, 1) for k, c in zip(vals, counts)) - M
    try:
        return brentq(f, 1e-9, 1 - 1e-9)
    except ValueError:
        return np.nan


def bayes_binom2(rq, n_list, x, u=1.0, v=1.0, grid=2000):
    """Posterior of b under a Beta(u,v) prior (numerical quadrature on a grid).
    Returns posterior mean, 95% credible interval, grid and density."""
    g = (np.arange(grid) + 0.5) / grid
    lp = loglik_binom2(rq, n_list, x, g) + (u - 1) * np.log(g) + (v - 1) * np.log1p(-g)
    d = np.exp(lp - lp.max())
    d /= d.sum() / grid
    cdf = np.cumsum(d) / grid
    mean = float(np.sum(g * d) / grid)
    lo, hi = g[np.searchsorted(cdf, 0.025)], g[np.searchsorted(cdf, 0.975)]
    return mean, (lo, hi), g, d
