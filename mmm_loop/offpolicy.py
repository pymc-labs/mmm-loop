"""Off-policy evaluation: scoring a budget rule the loop never ran.

Because every exploratory move is made at random with its probability written
down (the loop's logging hook), each perturbed wave is a small randomized
experiment, and the log supports honest counterfactual scoring of unrun
budget rules. This module ports PR #19's demo onto the packaged pipeline: it
grades the "fund the dark channel" rule offline from the eps-greedy arm's
logs, with two standard logged-experiment estimators.

For logged week :math:`t` with context (the reported plan) :math:`x_t`,
realized action :math:`a_t`, behavior propensity :math:`b(a_t \\mid x_t)`,
and reward :math:`r_t`, the importance weight is
:math:`w_t = \\pi(a_t \\mid x_t) / b(a_t \\mid x_t)` for target policy
:math:`\\pi`, and

.. math::

   \\hat V_{\\text{IPS}} = \\frac{1}{T} \\sum_t w_t r_t, \\qquad
   \\hat V_{\\text{DR}} = \\frac{1}{T} \\sum_t \\Big( \\hat q_\\pi(x_t) +
   w_t \\big(r_t - \\hat q(x_t, a_t)\\big) \\Big),

where :math:`\\hat q` is a direct-method reward model; here the loop's own
logged decision-time posterior mean pushed through the Hill steady-state
response, so the doubly robust (DR) estimator needs nothing the log does not
already contain. Plain IPS is unbiased but wild when matched weeks are rare;
DR starts from the model's prediction and uses the weights only to correct
its error.

The target rule matches the behavior gate cadence exactly and differs only
in aim: on exploration weeks it spreads the slice uniformly over the feasible
transfers whose recipient is the dark channel. Rewards are the true
steady-state revenue of the acted spend plus that week's realized noise (the
adstock transient set aside; a robustness variant re-scores on the raw noisy
observations), and the simulator supplies the true value of the rule to
grade both estimators.

References
----------
.. [1] Bottou, L., et al. (2013). "Counterfactual Reasoning and Learning
   Systems." Journal of Machine Learning Research 14.
.. [2] Dudik, M., Langford, J., and Li, L. (2011). "Doubly Robust Policy
   Evaluation and Learning." ICML.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mmm_loop.artifacts import REPO_ROOT
from mmm_loop.constants import EXPLORATION
from mmm_loop.explore import transfer_menu
from mmm_loop.names import Dir, File, OpeKey, PolicyLabel, RunKey
from mmm_loop.response import hill
from mmm_loop.worlds import Regime

OPE_DIR = REPO_ROOT / Dir.DATA / Dir.OPE
"""Committed behavior logs and frozen numbers of the off-policy demo."""

OPE_NUMBERS_PATH = OPE_DIR / File.OPE_NUMBERS_JSON
"""Where the CLI freezes the demo's numbers (quoted by the white paper)."""

BEHAVIOR_LABEL = PolicyLabel.EPS_GREEDY
"""The behavior policy: the only explorer whose conditional pick is stochastic
with a KNOWN propensity. The directed-family and UCB picks are deterministic
given the posterior, which importance weighting cannot invert; matched
Thompson's pick is stochastic (it hinges on a random posterior draw) but its
marginal propensity is not tractable, so its records log propensity NaN."""


@dataclass(frozen=True, eq=False)
class OffPolicyResult:
    """Per-replication estimates of the unrun rule's weekly revenue."""

    true_runs: NDArray[np.float64]
    ips_runs: NDArray[np.float64]
    dr_runs: NDArray[np.float64]
    ips_raw_runs: NDArray[np.float64]
    dr_raw_runs: NDArray[np.float64]
    matched_per_run: NDArray[np.int64]
    max_weight: float

    @property
    def true_value(self) -> float:
        """The rule's true weekly steady-state revenue over the logged contexts."""
        return float(self.true_runs.mean())

    @property
    def ips_mean(self) -> float:
        """Plain IPS estimate (mean across replications)."""
        return float(self.ips_runs.mean())

    @property
    def ips_std(self) -> float:
        """Spread of the per-replication IPS estimates (population std)."""
        return float(self.ips_runs.std())

    @property
    def dr_mean(self) -> float:
        """Doubly robust estimate (mean across replications)."""
        return float(self.dr_runs.mean())

    @property
    def dr_std(self) -> float:
        """Spread of the per-replication DR estimates (population std)."""
        return float(self.dr_runs.std())

    @property
    def spread_ratio(self) -> float:
        """IPS spread over DR spread (how much steadier DR is).

        Infinity when the DR estimates are exactly constant across
        replications (a degenerate log, not a division error).
        """
        if self.dr_std == 0.0:
            return float("inf")
        return self.ips_std / self.dr_std

    @property
    def zero_match_runs(self) -> int:
        """Replications containing no explore week matching the target rule."""
        return int(np.sum(self.matched_per_run == 0))


def _feasible_from_plan(
    s_plan: NDArray[np.float64],
    pairs: list[tuple[int, int]],
    steps: list[float],
    budget: float,
) -> list[tuple[int, int, float]]:
    """Reconstruct the wave's transfer menu from the logged plan."""
    return [
        (i, j, step)
        for (i, j) in pairs
        for step in steps
        if s_plan[i] - step >= 0.0 and s_plan[j] + step <= budget
    ]


def _rev_under(eta: NDArray[np.float64], s_vecs: Any) -> NDArray[np.float64]:
    """Predicted steady-state revenue of each spend vector under eta means."""
    s_arr = np.atleast_2d(np.asarray(s_vecs, dtype=float))
    r = hill(
        s_arr,
        np.exp(eta[None, :, 0]),
        np.exp(eta[None, :, 1]),
        np.exp(eta[None, :, 2]),
    )
    return r.sum(axis=1)


def evaluate_fund_dark_rule(
    runs: Sequence[Mapping[str, Any]],
    regime: Regime,
    *,
    eps_behavior: float = 0.10,
    target_channel: int | None = None,
) -> OffPolicyResult:
    """Score the "fund the dark channel" rule from eps-greedy behavior logs.

    Parameters
    ----------
    runs : sequence of mapping
        Per-replication eps-greedy run records carrying the logging-hook keys
        (``s_report``, ``explored``, ``move``, ``propensity``, ``n_feasible``,
        ``eta_mean``, ``rev_obs``, ``spend``, ``revenue``).
    regime : Regime
        Supplies the world truth (for the reward and the graded true value)
        and the default dark channel.
    eps_behavior : float, default 0.10
        The behavior policy's gate probability; the target rule shares it.
    target_channel : int, optional
        Recipient channel of the target rule; None means the regime's dark
        channel (``regime.gem_channel``).

    Returns
    -------
    OffPolicyResult
        Per-replication true values and IPS/DR estimates (steady-state reward
        and raw-observation robustness variants), matched-week counts, and
        the largest realized importance weight.
    """
    world = regime.world
    target = regime.gem_channel if target_channel is None else target_channel
    steps = [frac * world.budget for frac in EXPLORATION.transfer_step_fracs]
    pairs = transfer_menu(world.n_channels)

    def rev_true_ss(s_vecs: Any) -> NDArray[np.float64]:
        s_arr = np.atleast_2d(np.asarray(s_vecs, dtype=float))
        return hill(
            s_arr, world.beta[None, :], world.alpha[None, :], world.lam[None, :]
        ).sum(axis=1)

    ips_runs, dr_runs, true_runs = [], [], []
    ips_raw_runs, dr_raw_runs, matched_per_run = [], [], []
    max_weight = 0.0
    for r in runs:
        t_waves = len(r[RunKey.REVENUE])
        ips_t = np.zeros(t_waves)
        dr_t = np.zeros(t_waves)
        tru_t = np.zeros(t_waves)
        ips_raw_t = np.zeros(t_waves)
        dr_raw_t = np.zeros(t_waves)
        n_match = 0
        for t in range(t_waves):
            s_plan = np.asarray(r[RunKey.S_REPORT][t], dtype=float)
            feas = _feasible_from_plan(s_plan, pairs, steps, world.budget)
            prop_recon = (
                eps_behavior / len(feas)
                if r[RunKey.EXPLORED][t]
                else 1.0 - eps_behavior
            )
            if not np.isclose(prop_recon, r[RunKey.PROPENSITY][t]):
                raise ValueError(
                    f"logged propensity does not reproduce from the log at "
                    f"wave {t}: reconstructed {prop_recon}, "
                    f"logged {r[RunKey.PROPENSITY][t]}"
                )
            s_targets = []
            for i, j, step in feas:
                if j == target:
                    s_a = s_plan.copy()
                    s_a[i] -= step
                    s_a[j] += step
                    s_targets.append(s_a)
            if not s_targets:
                raise ValueError(
                    f"no feasible transfer into the target channel at wave {t}"
                )
            eta_t = np.asarray(r[RunKey.ETA_MEAN][t], dtype=float)
            q_pi = (1.0 - eps_behavior) * _rev_under(eta_t, s_plan)[
                0
            ] + eps_behavior * float(np.mean(_rev_under(eta_t, s_targets)))
            tru_t[t] = (1.0 - eps_behavior) * rev_true_ss(s_plan)[
                0
            ] + eps_behavior * float(np.mean(rev_true_ss(s_targets)))
            noise_t = r[RunKey.REV_OBS][t] - r[RunKey.REVENUE][t]
            reward = rev_true_ss(r[RunKey.SPEND][t])[0] + noise_t
            if r[RunKey.EXPLORED][t]:
                in_target = int(r[RunKey.MOVE][t][1]) == target
                w = (len(feas) / len(s_targets)) if in_target else 0.0
                n_match += int(in_target)
            else:
                w = 1.0
            max_weight = max(max_weight, w)
            q_logged = _rev_under(eta_t, r[RunKey.SPEND][t])[0]
            ips_t[t] = w * reward
            dr_t[t] = q_pi + w * (reward - q_logged)
            ips_raw_t[t] = w * r[RunKey.REV_OBS][t]
            dr_raw_t[t] = q_pi + w * (r[RunKey.REV_OBS][t] - q_logged)
        ips_runs.append(ips_t.mean())
        dr_runs.append(dr_t.mean())
        true_runs.append(tru_t.mean())
        ips_raw_runs.append(ips_raw_t.mean())
        dr_raw_runs.append(dr_raw_t.mean())
        matched_per_run.append(n_match)
    return OffPolicyResult(
        true_runs=np.array(true_runs),
        ips_runs=np.array(ips_runs),
        dr_runs=np.array(dr_runs),
        ips_raw_runs=np.array(ips_raw_runs),
        dr_raw_runs=np.array(dr_raw_runs),
        matched_per_run=np.array(matched_per_run),
        max_weight=max_weight,
    )


SLIM_KEYS = (
    RunKey.S_REPORT,
    RunKey.EXPLORED,
    RunKey.MOVE,
    RunKey.PROPENSITY,
    RunKey.N_FEASIBLE,
    RunKey.ETA_MEAN,
    RunKey.REV_OBS,
    RunKey.SPEND,
    RunKey.REVENUE,
)
"""Record keys the off-policy artifact keeps (everything the estimators read)."""


def slim_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Project a run record onto the keys the off-policy estimators consume.

    Parameters
    ----------
    record : mapping
        A full :class:`~mmm_loop.loop.RunRecord`.

    Returns
    -------
    dict
        The projection (plain numpy values, artifact-safe).
    """
    return {key: record[key] for key in SLIM_KEYS}


def load_ope_logs(root: Path | None = None) -> list[dict[str, Any]]:
    """Load the committed off-policy behavior logs, sorted by seed index.

    Parameters
    ----------
    root : pathlib.Path, optional
        Directory of ``seed_<s>.pkl`` files; defaults to ``data/ope/``.

    Returns
    -------
    list of dict
        One slim eps-greedy record per replication.
    """
    import pickle

    root = OPE_DIR if root is None else root
    paths = sorted(
        root.glob(File.SEED_GLOB),
        key=lambda p: int(p.stem.removeprefix(File.SEED_PREFIX)),
    )
    if not paths:
        raise FileNotFoundError(f"no off-policy logs under {root}")
    out = []
    for path in paths:
        with open(path, "rb") as f:
            out.append(pickle.load(f))
    return out


def payload(result: OffPolicyResult) -> dict[str, Any]:
    """The frozen ``ope_numbers.json`` content for a result.

    Parameters
    ----------
    result : OffPolicyResult
        The evaluated demo.

    Returns
    -------
    dict
        Rounded headline numbers plus provenance-relevant diagnostics.
    """
    return {
        OpeKey.BEHAVIOR: BEHAVIOR_LABEL,
        OpeKey.N_REPLICATIONS: int(len(result.true_runs)),
        OpeKey.TRUE_VALUE: round(result.true_value, 1),
        OpeKey.IPS_MEAN: round(result.ips_mean, 1),
        OpeKey.IPS_STD: round(result.ips_std, 1),
        OpeKey.DR_MEAN: round(result.dr_mean, 1),
        OpeKey.DR_STD: round(result.dr_std, 1),
        OpeKey.SPREAD_RATIO: round(result.spread_ratio, 1),
        OpeKey.IPS_RAW_MEAN: round(float(result.ips_raw_runs.mean()), 1),
        OpeKey.IPS_RAW_STD: round(float(result.ips_raw_runs.std()), 1),
        OpeKey.DR_RAW_MEAN: round(float(result.dr_raw_runs.mean()), 1),
        OpeKey.DR_RAW_STD: round(float(result.dr_raw_runs.std()), 1),
        OpeKey.MATCHED_MEAN: round(float(result.matched_per_run.mean()), 1),
        OpeKey.MATCHED_MIN: int(result.matched_per_run.min()),
        OpeKey.ZERO_MATCH_RUNS: result.zero_match_runs,
        OpeKey.MAX_WEIGHT: round(result.max_weight, 1),
        OpeKey.DR_ERROR_PCT: round(
            100.0 * abs(result.dr_mean - result.true_value) / result.true_value, 1
        ),
    }


def main(argv: list[str] | None = None) -> int:
    """CLI: regenerate the behavior logs and freeze the demo's numbers.

    Runs the stationary eps-greedy arm for the fleet's 20 seeds (identical
    seed formulas and reduced sweep sampler settings), writes the slim logs to
    ``data/ope/seed_<s>.pkl``, evaluates the fund-the-dark-channel rule, and
    freezes the numbers in ``data/ope/ope_numbers.json``.

    Parameters
    ----------
    argv : list of str, optional
        Unused; present for symmetry with the other CLIs.

    Returns
    -------
    int
        Process exit code.
    """
    import pickle
    import time

    from mmm_loop import worlds
    from mmm_loop.constants import FLEET
    from mmm_loop.estimate import RefitSampler
    from mmm_loop.explore import POLICY_MENU, POLICY_ORDER
    from mmm_loop.loop import run_loop
    from mmm_loop.sweep import sweep_seeds

    regime = worlds.stationary()
    sampler = RefitSampler(regime)
    k = POLICY_ORDER.index(BEHAVIOR_LABEL)
    policy, eps = POLICY_MENU[BEHAVIOR_LABEL]
    OPE_DIR.mkdir(parents=True, exist_ok=True)
    logs = []
    for s in range(FLEET.n_seeds):
        t0 = time.perf_counter()
        seed_base, noise_seed, act_seed = sweep_seeds(k, s)
        record = run_loop(
            regime,
            policy,
            eps=eps,
            seed_base=seed_base,
            noise_seed=noise_seed,
            act_seed=act_seed,
            mcmc_tune=FLEET.sampler.tune,
            mcmc_draws=FLEET.sampler.draws,
            chains=FLEET.sampler.chains,
            sampler=sampler,
        )
        slim = slim_record(record)
        path = OPE_DIR / f"{File.SEED_PREFIX}{s}.pkl"
        tmp = path.with_suffix(".pkl.tmp")
        with open(tmp, "wb") as f:
            pickle.dump(slim, f)
        tmp.replace(path)
        logs.append(slim)
        print(f"  seed {s:2d} {time.perf_counter() - t0:6.1f}s -> {path}", flush=True)
    result = evaluate_fund_dark_rule(logs, regime, eps_behavior=eps)
    frozen = payload(result)
    frozen[OpeKey.PROVENANCE] = (
        "python -m mmm_loop.offpolicy: stationary eps-greedy arm, fleet seed formulas "
        f"(k={k}), tune=draws=200, 4 chains; target = fund the dark channel"
    )
    OPE_NUMBERS_PATH.write_text(json.dumps(frozen, indent=2) + "\n")
    print(json.dumps(frozen, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
