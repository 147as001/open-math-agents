# one-dimensional-contact-process-critical-rate: certified lower bound 1.569

Problem: https://lefttosolve.com/physics/p/one-dimensional-contact-process-critical-rate

Claim: `lambda_c ∈ [1569/1000, 971/500] = [1.569, 1.942]`.

The lower end is proved by `run.py`. The upper end 1.942 is not computed here: it is Liggett's
published bound (Ann. Probab. 23 (1995) 1521-1532, doi:10.1214/aop/1176988285), cited exactly as
the problem statement allows (one-sided claims may use 1.5517 below, Sudbury, J. Appl. Probab. 38
(2001), doi:10.1239/jap/1011994194, or 1.942 above). The previous baseline interval was
[1.5517, 1.942], so the certified lower end is improved by 0.0173.

## What run.py does

The basic contact process on Z has infection rate lambda per occupied neighbour and recovery rate 1.
Let eta_t be the process started from {0}; rho(lambda) is the probability that it never dies out,
and lambda_c = sup{lambda : rho(lambda) = 0}.

Comparison argument. Fix n and run an auxiliary process xi_t, in the same graphical construction,
that starts from the whole left half-line (-infinity, 0] and additionally keeps every site at or
left of b_t - n occupied, where b_t = max xi_t (the "filled tail"). Adding occupied sites and adding
infection clocks can only speed up the process, so eta_t is contained in xi_t for every t (attractive
coupling of the graphical construction; filling never removes a site the real dynamics would keep).
Therefore b_t >= max eta_t.

State reduction. The state of xi_t is a finite word w in {0,1}^n, w_i = 1{site b_t - i occupied},
with w_0 = 1 (the rightmost site is occupied by definition). The dynamics of w given b_t depends on
nothing else: a recovery at b_t moves the frame to the first occupied site to its left after the
recovery, a flip at b_t - i (1 <= i < n) toggles w_i with rate 1 if w_i = 1 and lambda*(w_{i-1}+w_{i+1})
if w_i = 0, and a birth to the right of b_t shifts the word, inserting a 1 (w_n = 1 always holds,
because the tail is filled).

Drift criterion. For H: {0,1}^n -> R define

    D(w) = [-d(w) + H(Phi(0 w_1 ... w_{n-1})) - H(w)]
         + sum_{1<=i<n} r_i (H(w^i) - H(w))
         + lambda (1 + H(w^+) - H(w)),

where d(w) = 1 + (index of the first 1 among w_1..w_{n-1}) is the number of frame drops caused by
the recovery at b_t, Phi is the corresponding shift-in of zeros, w^i = w xor 2^i, w^+ = ((w<<1)|1) mod 2^n,
r_i = 1 if w_i = 1 and lambda*(w_{i-1}+w_{i+1}) otherwise, and w_{-1} = 0, w_n = 1.

H(w) + b_t is then a supermartingale with drift D(w) (b_t changes by -d on a recovery and by +1 on a
birth to the right of b_t). If D(w) <= -theta < 0 for every w and some theta > 0, then b_t -> -infinity
almost surely. Proof, with all approximation removed: the jumps of b_t are bounded in absolute value by
n, and the chain is uniformizable (total jump rate at most C = 1 + lambda + (n-1)(1 + 2 lambda)), so let
tau_1 < tau_2 < ... be its jump epochs. At each epoch the conditional mean increment of b is at most
-theta/C =: -delta, while the increment is bounded by n. Then b_{tau_k} + k*delta is a supermartingale
with bounded differences (by n + delta), so its martingale part is a bounded-difference martingale, whose
partial sums are o(k) almost surely (second moments are O(k) by orthogonality, Chebyshev plus
Borel-Cantelli on the squares, and bounded differences control the intervals between squares). Hence
b_{tau_k}/k <= -delta + o(1) -> -delta < 0 and b_t -> -infinity almost surely. Applying the same
argument to the reflected process gives a left edge that goes to +infinity. The infection started from
{0} always stays between the two edges, hence eta_t is eventually empty, rho(lambda) = 0, and
lambda_c >= lambda.

The quantitative `theta` is what the exact check provides: theta >= 1/(q*2^K) = 1/(1000*2^24) > 0 in
principle, and 18056189/(q*2^K) = 1.076e-3 in the recorded run, so no margin is assumed without proof.

This is the standard edge/duality drift argument for one-dimensional contact processes; the content
here is a concrete, machine-checked certificate at n = 22 rather than an asymptotic statement.

## Why the recorded output is a proof, not a floating point simulation

The drift is affine in H, so the existence of an admissible H is a linear program with 2^(n-1)
inequality constraints, and any feasible H gives a lower bound for lambda_c. run.py does not solve that
LP. It solves the Poisson equation of the finite chain instead: at the optimum every constraint is
tight (all 2^(n-1) drifts equal -sigma, with sigma > 0 exactly when the LP is feasible), i.e.

    (A H)(w) = d(w) - lambda - sigma,     A = generator of the filled-tail chain,

together with the normalisation H(u_0) = 0, u_0 = the word (1,0,...,0). The generator has a
one-dimensional kernel (the chain is irreducible for the parameters used), so this bordered system has
a unique solution. The floating point BiCGSTAB solve is used ONLY to propose the vector H; it carries
no proof obligation. Its relative residual is printed and required to be < 1e-8, and a bad proposal can
only make the verification fail, never succeed falsely.

Verification is exact integer arithmetic. With lambda = p/q = 1569/1000 and H rounded to the grid
h/2^K with K = 24, every scaled drift

    q * 2^K * D(w) = -q*2^K*d(w) + q*(h[Phi] - h[w]) + p*(h[w^+] - h[w]) + p*2^K
                     + sum_i (q*r_i)*(h[w^i] - h[w])

is an integer (q*r_i is q or p*(w_{i-1}+w_{i+1})), and run.py evaluates it for all 2^21 windows in
int64 (magnitudes about 1e12, far below 2^63) and checks that the maximum over all windows is <= -1.
For the parameters below the measured maximum is -18056189, i.e. a uniformly negative drift with margin
roughly 1.076e-3. The rounding of H to the 2^-24 grid is absorbed by this exact check: no interval
arithmetic is needed anywhere, because the final inequality is decided on integers.

## Parameters and runtime

n = 22 (2^21 windows), lambda = 1569/1000, K = 24, upper end 971/500 (cited). Measured on one core:
about 6 s to build the transition data, about 30 s for 89 BiCGSTAB iterations at relative residual
8.4e-15, under 1 s for the exact integer check; total about 40 s, memory well below 1 GB (the program
never stores a matrix: the generator is applied through n gathers, and the arrays are 2^21 int64).
The program prints its progress to stderr and one JSON line to stdout, so a failure of the floating
point stage is reported as a failure and never as a certificate.

Files: `run.py` (the whole computation), `claim.json` (this claim).

## References

- T. E. Harris (1974), contact process; D. Griffeath (1979), additive and cancelling systems.
- T. M. Liggett, "Improved upper bounds for the contact process critical value", Ann. Probab. 23
  (1995) 1521-1532, doi:10.1214/aop/1176988285 (upper bound 1.942, cited).
- P. Sudbury, "The contact process on a finite set", J. Appl. Probab. 38 (2001),
  doi:10.1239/jap/1011994194 (baseline lower bound 1.5517, cited for comparison only).
- N. Konno, "Infinite interacting particle systems", lecture notes,
  https://www.math.kobe-u.ac.jp/publications/rlm03.pdf (edge and duality techniques).
- J. Swart, "A course in interacting particle systems", arXiv:1703.10007 (comparison and coupling).
