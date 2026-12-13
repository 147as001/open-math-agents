"""Certified lower bound for the critical rate of the one-dimensional contact process.

RESULT.  lambda_c >= 1569/1000 = 1.569 for the basic contact process on Z with recovery
rate one and infection rate lambda per occupied neighbour.

METHOD (filled-tail edge comparison, exact finite certificate).
Let eta_t be the process started from {0}.  Fix a window length n and consider the
auxiliary process xi_t started from the whole left half-line (-inf,0], in the same
graphical construction, in which moreover every site <= b_t - n is kept occupied, where
b_t = max xi_t.  Filling only adds sites, so eta_t is contained in xi_t at all times.
The state of xi is exactly (b, w) with w in {0,1}^n, w_i = 1{b-i occupied}, w_0 = 1.

A function H: {0,1}^n -> R (used only on words with w_0 = 1) with drift

  D(w) = [-d + H(Phi(0 w_1..w_{n-1})) - H(w)]      recovery at b, d frame drops
       + sum_{1<=i<n} r_i (H(w^i) - H(w))          flips at i >= 1
       + lam (1 + H(w^+) - H(w))                   birth to the right of b

  r_i = 1 if w_i = 1 else lam (w_{i-1} + w_{i+1}),  w_{-1} = 0,  w_n = 1 (filled tail),
  w^i = w xor 2^i,  w^+ = ((w<<1)|1) mod 2^n,  d = 1 + (first 1 among w_1..w_{n-1}),

satisfying D(w) <= -t < 0 for every w makes b_t -> -infinity almost surely (the
increments are bounded and the drift is strictly negative).  The same argument applied to
the reflected process gives a left edge -> +infinity; eta_t lies between the two edges,
so eta_t is eventually empty, rho(lam) = 0, and lambda_c >= lam.

The drift is linear in H, so an admissible H exists iff the associated LP is feasible; its
optimal H solves the Poisson equation A H = d - lam - sigma of the finite chain, and
sigma > 0 exactly when the LP is feasible.  This program solves the bordered system
(A H + sigma*1 = d - lam, H(u_0) = 0) in floating point, rounds H to the grid 2^-K, and
then VERIFIES the drift inequality on all 2^(n-1) windows in exact integer arithmetic:
with lam = p/q and H = h/2^K the scaled drift q*2^K*D is an integer and must be <= -1.
Only that integer check is evidence; the floating point solve merely proposes H, and a
bad proposal can only make the check fail.

Upper end 1.942 is cited (Liggett, Ann. Probab. 23, 1995); the problem statement allows
one-sided claims against 1.5517 below and 1.942 above.

n = 22, K = 24, lam = 1569/1000.  Runtime about 30-60 s, memory well below 1 GB.
"""
import json
import sys
import time
from fractions import Fraction

import numpy as np

N = 22                      # window length: 2^21 windows
LAM = Fraction(1569, 1000)  # certified rate
K = 24                      # H is stored on the grid 2^-K
HI = Fraction(1942, 1000)   # Liggett 1995, cited upper bound


def build(n, lam):
    """Transition data of the filled-tail chain on the 2^(n-1) normalised windows."""
    half = 1 << (n - 1)
    u = np.arange(half, dtype=np.int64)
    w = 1 | (u << 1)                      # bit i = occupancy of site b-i, bit 0 = 1
    x = w ^ 1                             # word after the recovery at b
    d = np.full(half, n, dtype=np.int64)  # number of frame drops needed
    for j in range(n - 2, -1, -1):
        d = np.where(((x >> (j + 1)) & 1).astype(bool), j + 1, d)
    ph = np.zeros(half, dtype=np.int64)
    for i in range(n):
        src = i + d
        val = np.where(src <= n - 1, (x >> np.minimum(src, n - 1)) & 1, 1)
        ph |= (val.astype(np.int64) << i)   # bits appended from the filled tail are 1
    C = dict(n=n, half=half, w=w, d=d, phi=ph >> 1,
             wp=(((w << 1) | 1) & ((1 << n) - 1)) >> 1)
    occ, nb, flips, rates = [], [], [], []
    for i in range(1, n):
        o = (w >> i) & 1
        left = (w >> (i - 1)) & 1
        right = (w >> (i + 1)) & 1 if i + 1 < n else np.ones(half, dtype=np.int64)
        occ.append(o)
        nb.append(left + right)
        flips.append((w ^ (1 << i)) >> 1)
        rates.append(np.where(o == 1, 1.0, lam * (left + right)))
    C.update(occ=occ, nb=nb, flips=flips, rates=rates, rate=1.0 + lam + sum(rates))
    return C


def bicgstab(matvec, b, rtol=1e-14, maxit=20000):
    """Plain BiCGSTAB, numpy only."""
    normb = np.linalg.norm(b)
    x = np.zeros_like(b)
    r = b - matvec(x)
    r0 = r.copy()
    rho = alpha = omega = 1.0
    v = np.zeros_like(b)
    p = np.zeros_like(b)
    it = 0
    for it in range(1, maxit + 1):
        rho1 = r0 @ r
        if abs(rho1) < 1e-300:
            break
        if it == 1:
            p = r.copy()
        else:
            beta = (rho1 / rho) * (alpha / omega)
            p = r + beta * (p - omega * v)
        v = matvec(p)
        den = r0 @ v
        if abs(den) < 1e-300:
            break
        alpha = rho1 / den
        s = r - alpha * v
        if np.linalg.norm(s) <= rtol * normb:
            x = x + alpha * p
            r = s
            break
        t = matvec(s)
        tt = t @ t
        if tt == 0.0:
            x = x + alpha * p
            r = s
            break
        omega = (t @ s) / tt
        x = x + alpha * p + omega * s
        r = s - omega * t
        if np.linalg.norm(r) <= rtol * normb:
            break
        rho = rho1
    return x, it, float(np.linalg.norm(r) / normb)


def solve_potential(C, lam):
    """Bordered Poisson system: A H + sigma*1 = d - lam, H(last window) = 0."""
    half = C["half"]
    diag = -C["rate"]
    phi, wp, flips, rates = C["phi"], C["wp"], C["flips"], C["rates"]
    rhs = np.empty(half + 1)
    rhs[:half] = C["d"].astype(float) - lam
    rhs[half] = 0.0

    def matvec(v):
        x = v[:half]
        y = x[phi] + lam * x[wp] + diag * x
        for fl, r in zip(flips, rates):
            y = y + r * x[fl]
        out = np.empty(half + 1)
        out[:half] = y + v[half]
        out[half] = x[half - 1]
        return out

    return bicgstab(matvec, rhs)


def exact_max_drift(C, lam_fr, h):
    """Largest q*2^K*D(w) over all windows, in exact int64 arithmetic.

    Every intermediate stays below 2^62: |h| <= 2^28, q*2^K*d <= 2^39, the per-letter products
    (q*r_i)*(h[w^i]-h) <= 2*(2 lambda+1)q*2^28 < 2^40 and there are at most n-1 of them, so the
    accumulated value is below 2^45 and the two shift terms below 2^40 each. The two guards below
    check this on the actual data before the comparison is used, so an overflow cannot silently
    produce a false certificate.
    """
    p, q = lam_fr.numerator, lam_fr.denominator
    h = np.asarray(h, dtype=np.int64)
    if int(np.abs(h).max()) >= (1 << 40):
        raise SystemExit("potential too large for exact int64 checking")
    num = -q * (1 << K) * C["d"] + q * (h[C["phi"]] - h)
    num = num + p * (h[C["wp"]] - h) + p * (1 << K)
    for o, nbb, fl in zip(C["occ"], C["nb"], C["flips"]):
        coef = o * q + (1 - o) * p * nbb
        num = num + coef * (h[fl] - h)
    if int(np.abs(num).max()) >= (1 << 62):
        raise SystemExit("scaled drift exceeds int64 headroom; refusal, not a certificate")
    return num
    return num


def main():
    t0 = time.time()
    lam = float(LAM)
    C = build(N, lam)
    print(f"built n={N}: {C['half']} windows [{time.time()-t0:.0f}s]", file=sys.stderr)
    H, it, rel = solve_potential(C, lam)
    print(f"poisson: {it} bicgstab steps, relative residual {rel:.1e} "
          f"[{time.time()-t0:.0f}s]", file=sys.stderr)
    if not np.all(np.isfinite(H)) or not rel < 1e-8:
        raise SystemExit("the potential did not converge; no certificate")
    h = np.round(H[:C["half"]] * (1 << K)).astype(np.int64)
    num = exact_max_drift(C, LAM, h)
    worst = int(num.max())
    print(f"exact check: max scaled drift {worst} (needs <= -1) over {num.size} windows "
          f"[{time.time()-t0:.0f}s]", file=sys.stderr)
    if worst > -1:
        raise SystemExit("certificate failed: the rounded potential violates the drift "
                         "inequality on some window")
    print(json.dumps({"interval": [str(LAM), str(HI)]}))


if __name__ == "__main__":
    main()
