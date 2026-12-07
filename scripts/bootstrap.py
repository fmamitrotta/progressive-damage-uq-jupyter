# Code under BSD-3-Clause (see LICENSE). (c) 2026 Francesco Mario Antonio Mitrotta.
"""
bootstrap.py
------------
Convergence machinery for an open-ended Monte Carlo campaign: `bootstrap_ci` (a percentile
bootstrap confidence interval for any statistic), `ConvergenceChecker` (a stopping rule on the
relative half-width of that interval for a percentile of the output) and
`min_samples_for_quantile_ci` (the smallest sample size at which a distribution-free interval on
a quantile can exist at all).

What is deliberately NOT here: the loop that grows a campaign. That batching logic is
solver-specific -- it hands a campaign driver (such as `mc_campaign.run_campaign`) a longer
prefix of the input pool each time, i.e. it launches more Abaqus jobs. Everything in this
module, by contrast, only ever touches an array of numbers already in hand, so samples that
come from somewhere else entirely (a closed-form map, say) can reuse the criterion without
inheriting the subprocess machinery.

Nothing in this module touches Abaqus, and nothing in it imports `abaqus` or `odbAccess`, so
unlike `build_fiber_tension.py` it is safe to import directly into a live Jupyter kernel.
"""
import numpy as np
from scipy.stats import bootstrap

__all__ = ["bootstrap_ci", "ConvergenceChecker", "min_samples_for_quantile_ci"]


def bootstrap_ci(x, statfunc, n_boot=1000, rng=None):
    '''Percentile-method bootstrap CI for any statistic. `statfunc(a, axis)` must compute the
    statistic ALONG `axis` -- np.mean and np.percentile both do this already, which is what
    lets every one of the n_boot replicates be computed in a single vectorised call instead of
    a Python loop over resamples.

    The point estimate is `statfunc` applied to the ORIGINAL sample; the replicates describe
    its bootstrap uncertainty (the two are distinct, which is why both are returned: this one
    function is what every convergence check calls).
    '''
    x = np.asarray(x, dtype=float)
    estimate = float(statfunc(x, axis=0))
    # SciPy does the resampling WITH replacement and takes the 2.5th and 97.5th percentiles of
    # the replicates. With the same generator it draws exactly the resamples that a hand-written
    # loop (`rng.integers(0, n, n)`, n_boot times) would, so the two give identical numbers.
    res = bootstrap((x,), statfunc, n_resamples=n_boot, method="percentile", rng=rng)
    ci_lo, ci_hi = res.confidence_interval
    half_width = 0.5 * (ci_hi - ci_lo)
    return {
        "n": len(x), "estimate": estimate, "ci_low": float(ci_lo), "ci_high": float(ci_hi),
        "half_width": float(half_width), "rel_half_width": float(half_width / abs(estimate)),
        "replicates": res.bootstrap_distribution,
    }


class ConvergenceChecker:
    '''Stateful convergence criterion for an open-ended Monte Carlo campaign: keep adding
    samples, bootstrapping a fresh confidence interval on the order-statistic Q5% after every
    batch, until that interval's relative half-width drops to (or below) the 1% target for the
    FIRST time. `n_min` is not this class's job to enforce -- the existence condition
    (see `min_samples_for_quantile_ci` below) means no check below n_min could ever pass
    anyway, so the caller's batching loop simply never calls `check` before then.

    Call `check(sample)` once per batch, with every completed sample so far.
    '''

    def __init__(self, label, p=0.05, target_rel_half_width=0.01, n_boot=1000, rng=None, unit="N",
                 verbose=True):
        self.label = label                              # a short tag, printed with every check, so several campaigns' logs are easy to tell apart
        self.p = p                                       # which percentile to track (0.05 -> Q5%)
        self.target_rel_half_width = target_rel_half_width  # the 1% stopping target
        self.n_boot = n_boot                             # bootstrap resamples per check (B)
        self.unit = unit                                 # printed after the estimate: "N" for a force, "mm" for a displacement, ...
        # One line is printed per check, which is the useful log when the criterion itself is
        # being studied; a caller running several campaigns at once may only want their final
        # result, and passes verbose=False to silence the per-check line without losing
        # anything -- every check is still recorded in self.history either way.
        self.verbose = verbose
        # A dedicated random generator for THIS checker's own bootstrap draws, kept separate
        # from whatever generator drew the input samples themselves, so the two streams of
        # randomness cannot interfere with each other, and re-used (not re-seeded) across
        # calls so consecutive checks draw fresh, independent resamples.
        self.rng = rng if rng is not None else np.random.default_rng()
        self.history = []        # one bootstrap result dict per check() call, for later plotting

    def check(self, sample):
        # A sample that failed to produce a value contributes NaN; drop it before
        # bootstrapping, since np.percentile has no sensible answer for a NaN-contaminated row.
        sample = np.asarray(sample, dtype=float)
        sample = sample[~np.isnan(sample)]

        # The statistic being bootstrapped: the p-th percentile, read directly off the sample
        # (or off each resample) as an order statistic -- no smoothing.
        q_fn = lambda a, axis: np.percentile(a, 100 * self.p, axis=axis)
        result = bootstrap_ci(sample, q_fn, n_boot=self.n_boot, rng=self.rng)
        self.history.append(result)   # keep every check, so the convergence plots can show the whole trajectory

        passed = result["rel_half_width"] <= self.target_rel_half_width
        if self.verbose:
            print(f"[{self.label}] n={result['n']:4d}  "
                  f"Q{100 * self.p:.0f}%_hat={result['estimate']:8.2f} {self.unit}  "
                  f"95% CI=[{result['ci_low']:8.2f}, {result['ci_high']:8.2f}]  "
                  f"rel_half_width={100 * result['rel_half_width']:.3f}%  "
                  f"({'CONVERGED' if passed else 'not yet'})")
        return passed


def min_samples_for_quantile_ci(p=0.05, alpha=0.05, batch_size=None):
    """Smallest N below which a (1-alpha) distribution-free interval on Q_p cannot exist at all
    -- the existence bound, as a function rather than a hard-coded 60.

    The derivation: an order-statistic interval for Q_p is bounded by the
    sample's own extremes, [x_(1), x_(N)]. That widest possible interval still fails to cover
    Q_p whenever every one of the N points happens to land on the same side of it, which
    happens with probability p**N + (1-p)**N (all above, or all below). A (1-alpha) interval
    can only exist once that failure probability is itself below alpha:

        p**N + (1-p)**N <= alpha   ==>   N >= ln(alpha) / ln(1-p)

    (the p**N term is negligible for small p). At p = alpha = 0.05 this gives N >= 58.4, i.e.
    N >= 59. `batch_size`, if given, rounds that up onto a check grid of that spacing -- 60 for
    10-sample batches -- since a criterion checked only every `batch_size` samples
    can never stop between grid points anyway.

    The bound is symmetric in p <-> 1-p: "all N points land on the same side of Q_p" has
    probability p**N + (1-p)**N either way, so Q_5% and Q_95% share the same n_min. The
    small-p approximation used just above only holds for the SMALLER of the two tails, though
    -- at p=0.95 the dropped term (0.95**N) is the dominant one, not the negligible one -- so
    `p` is first folded onto whichever side of 0.5 it actually is:
    """
    p = min(p, 1.0 - p)
    n_min = int(np.ceil(np.log(alpha) / np.log(1.0 - p)))
    if batch_size is not None:
        n_min = int(np.ceil(n_min / batch_size) * batch_size)
    return n_min
