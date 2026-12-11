"""String names that more than one place of the study has to agree on.

A name lives here when two functions, two modules, a test, a notebook, or a
committed artifact have to use the same string: policy labels, run-record
keys, model dimensions and variables, number-sheet keys, figure and file
names. Each name is a ``Final`` string attribute of a plain class, so a type
checker reports a typo as an unknown attribute and the runtime value stays a
plain ``str`` (safe for PyMC, pickle and json).

The values are part of the reproducibility contract: the committed fleet
pickles, the off-policy logs and the number sheets in ``data/`` store them, so
they must not change. A string that only one function uses stays in that
function, and so do plot labels, error messages, command-line flags, and the
option strings of third-party APIs.

The module imports nothing from ``mmm_loop``, so any module can import it
without a cycle.
"""

from typing import Final


class PolicyLabel:
    """Labels of the eight budget policies.

    The first eight are the engine labels of the fleet roster
    (``mmm_loop.explore.POLICY_ORDER``), which key the committed pickles.
    ``THOMPSON_AGGRESSIVE`` and ``UCB_MATCHED`` are the display labels the
    paper uses for the engine labels ``THOMPSON`` and ``UCB``.
    """

    GREEDY: Final = "greedy"
    SPREAD: Final = "spread"
    EPS_GREEDY: Final = "eps-greedy 0.10"
    DIRECTED: Final = "directed 0.10"
    THOMPSON: Final = "thompson"
    UCB: Final = "ucb"
    ANNEALED_DIRECTED: Final = "annealed directed"
    THOMPSON_MATCHED: Final = "thompson matched"
    THOMPSON_AGGRESSIVE: Final = "thompson aggressive"
    UCB_MATCHED: Final = "ucb matched"


class PolicyKey:
    """Decision rules that ``run_loop`` and ``apply_policy`` dispatch on."""

    GREEDY: Final = "greedy"
    SPREAD: Final = "spread"
    EPS_GREEDY: Final = "eps_greedy"
    DIRECTED: Final = "directed"
    DIRECTED_ANNEAL: Final = "directed_anneal"
    THOMPSON: Final = "thompson"
    THOMPSON_MATCHED: Final = "thompson_matched"
    UCB_MATCHED: Final = "ucb_matched"


class RegimeName:
    """Names of the three regimes (worlds) of the study."""

    STATIONARY: Final = "stationary"
    GEM: Final = "gem"
    SHOCK: Final = "shock"


class RunKey:
    """Keys of a run record (``RunRecord``) and of a per-wave ``PolicyRecord``.

    ``EPS_T``, ``EXPLORED``, ``MOVE``, ``U_T`` and ``N_FEASIBLE`` are the keys
    of a ``PolicyRecord``. The committed fleet pickles store these keys.
    """

    SPEND: Final = "spend"
    CI_LAMBDA: Final = "ci_lambda"
    REVENUE: Final = "revenue"
    REGRET: Final = "regret"
    CUM_REGRET: Final = "cum_regret"
    DECISION_OK: Final = "decision_ok"
    DIVERGENCES: Final = "divergences"
    EPS_T: Final = "eps_t"
    U_T: Final = "u_t"
    EXPLORED: Final = "explored"
    MOVE: Final = "move"
    X_LOG: Final = "x_log"
    Y_LOG: Final = "y_log"
    ORACLE: Final = "oracle"
    S_REPORT: Final = "s_report"
    ETA_MEAN: Final = "eta_mean"
    REV_OBS: Final = "rev_obs"
    N_FEASIBLE: Final = "n_feasible"
    PROPENSITY: Final = "propensity"


class Dim:
    """Dimension names of the PyMC models."""

    CHANNEL: Final = "channel"
    OBS: Final = "obs"


class Var:
    """Variable names of the refit model of :mod:`mmm_loop.estimate`.

    ``X_OBS``, ``Y_OBS`` and ``SIGMA_VEC`` are its data, the three ``LOG_``
    names its free variables. ``DIVERGING`` is the divergence flag of the
    sampler statistics of every fit.
    """

    X_OBS: Final = "x_obs"
    Y_OBS: Final = "y_obs"
    SIGMA_VEC: Final = "sigma_vec"
    LOG_BETA: Final = "log_beta"
    LOG_ALPHA: Final = "log_alpha"
    LOG_LAMBDA: Final = "log_lambda"
    DIVERGING: Final = "diverging"


class MMMVar:
    """Variables of the pymc-marketing ``MMM`` that more than one place reads."""

    SATURATION_SLOPE: Final = "saturation_slope"
    SATURATION_KAPPA: Final = "saturation_kappa"
    SATURATION_BETA: Final = "saturation_beta"
    ADSTOCK_ALPHA: Final = "adstock_alpha"
    CHANNEL_CONTRIBUTION: Final = "channel_contribution"
    Y: Final = "y"


class Group:
    """InferenceData groups that more than one function reads."""

    POSTERIOR: Final = "posterior"


class Column:
    """Columns of the business-as-usual data frames."""

    DATE: Final = "date"
    Y: Final = "y"


class FleetKey:
    """Keys of ``data/fleet/fleet_numbers.json`` above the per-policy level.

    The regime blocks are keyed by :class:`RegimeName`; the per-policy entries
    of a ``POLICIES`` block are keyed by :class:`PolicyStat`.
    """

    META: Final = "meta"
    PROVENANCE: Final = "provenance"
    N_SEEDS: Final = "n_seeds"
    WAVES: Final = "waves"
    DOLLAR_ANCHOR_USD: Final = "dollar_anchor_usd"
    PRIOR_WIDTH_LAMBDA1: Final = "prior_width_lambda1"
    ANNUAL_ORACLE: Final = "annual_oracle"
    CANONICAL_NAMES: Final = "canonical_names"
    GEM_ORACLE_SPEND: Final = "gem_oracle_spend"
    MOVE_SIZE_PANEL: Final = "move_size_panel"
    POLICIES: Final = "policies"
    COUNTS: Final = "counts"
    PCTS: Final = "pcts"
    PREMIUM_PTS_DIRECTED_VS_GREEDY: Final = "premium_pts_directed_vs_greedy"
    PREMIUM_USD_50M: Final = "premium_usd_50M"
    PAYBACK_YEAR_END: Final = "payback_year_end"
    PAYBACK_YEAR_END_USD_K: Final = "payback_year_end_usd_k"
    DECISION_OK_WORST_PCT: Final = "decision_ok_worst_pct"
    AIMED: Final = "aimed"
    FUNDS_GEM: Final = "funds_gem"


class PolicyStat:
    """Keys of one policy's entry in a ``policies`` block of the fleet sheet."""

    WIDTH_MED: Final = "width_med"
    WIDTH_IQR: Final = "width_iqr"
    REGRET_PCT_MED: Final = "regret_pct_med"
    DOLLARS_GIVEN_UP_M: Final = "dollars_given_up_M"
    BLUR_REMOVED_PCT: Final = "blur_removed_pct"
    DIALS: Final = "dials"
    EXTRA_M_VS_GREEDY: Final = "extra_M_vs_greedy"
    BEATS_GREEDY: Final = "beats_greedy"
    FINAL_SHARE_PCT: Final = "final_share_pct"


class Dial:
    """Keys of one policy's exploration dials (the ``dials`` entry)."""

    EXPLORE_RATE: Final = "explore_rate"
    LARGE_STEP_SHARE: Final = "large_step_share"
    EPS_MEAN: Final = "eps_mean"
    MOVES_TOTAL: Final = "moves_total"
    MOVES_FIRST_HALF: Final = "moves_first_half"
    MOVES_SECOND_HALF: Final = "moves_second_half"


class Aimed:
    """Keys of one policy's entry in the ``aimed`` block (where the moves landed)."""

    EXPLORE_WEEKS: Final = "explore_weeks"
    INTO_DARK_PCT: Final = "into_dark_pct"
    BEND_BAND_PCT: Final = "bend_band_pct"


class Count:
    """Keys of the stationary win counts (the ``counts`` block)."""

    DIRECTED_TIGHTER_THAN_EPS: Final = "directed_tighter_than_eps"
    DIRECTED_TIGHTER_THAN_GREEDY: Final = "directed_tighter_than_greedy"
    EPS_TIGHTER_THAN_GREEDY: Final = "eps_tighter_than_greedy"
    UCB_TIGHTER_THAN_GREEDY: Final = "ucb_tighter_than_greedy"
    MATCHED_TIGHTER_THAN_GREEDY: Final = "matched_tighter_than_greedy"
    ANNEALED_TIGHTER_THAN_GREEDY: Final = "annealed_tighter_than_greedy"
    DIRECTED_TIGHTER_THAN_MATCHED: Final = "directed_tighter_than_matched"
    ANNEALED_TIGHTER_THAN_DIRECTED: Final = "annealed_tighter_than_directed"
    ANNEALED_CHEAPER_THAN_DIRECTED: Final = "annealed_cheaper_than_directed"
    UCB_CHEAPER_THAN_GREEDY: Final = "ucb_cheaper_than_greedy"
    MATCHED_EARNS_MORE_THAN_DIRECTED: Final = "matched_earns_more_than_directed"
    AGGRESSIVE_EARNS_MORE_THAN_EPS: Final = "aggressive_earns_more_than_eps"
    AGGRESSIVE_EARNS_MORE_THAN_DIRECTED: Final = "aggressive_earns_more_than_directed"
    DIRECTED_FAMILY_SHARPEST_OF_ACTIVE: Final = "directed_family_sharpest_of_active"
    GREEDY_BLURRIEST_OF_ACTIVE: Final = "greedy_blurriest_of_active"


class Pct:
    """Keys of the stationary median percentage gaps (the ``pcts`` block)."""

    DIRECTED_VS_EPS_PCT_TIGHTER: Final = "directed_vs_eps_pct_tighter"
    DIRECTED_VS_GREEDY_PCT_TIGHTER: Final = "directed_vs_greedy_pct_tighter"
    DIRECTED_VS_MATCHED_PCT_TIGHTER: Final = "directed_vs_matched_pct_tighter"
    SPREAD_VS_GREEDY_PCT_TIGHTER: Final = "spread_vs_greedy_pct_tighter"


class MoveSizeKey:
    """Keys of the ``move_size_panel`` block.

    ``SMALL_STEP`` and ``LARGE_STEP`` key the two menu steps in ``STEPS``: the
    transfer step fractions formatted with two decimals.
    """

    HISTORY_WEEKS: Final = "history_weeks"
    STEPS: Final = "steps"
    GAIN_SHARE_PCT: Final = "gain_share_pct"
    WEEKLY_COST_PCT: Final = "weekly_cost_pct"
    SMALL_STEP: Final = "0.10"
    LARGE_STEP: Final = "0.25"


class LedgerKey:
    """Keys of one policy's row of ``evaluate.dollars_ledger``."""

    CUM_REGRET_UNITS: Final = "cum_regret_units"
    REGRET_PCT_OF_ORACLE: Final = "regret_pct_of_oracle"
    REGRET_USD: Final = "regret_usd"
    EARNED_USD: Final = "earned_usd"
    EXTRA_VS_GREEDY_USD: Final = "extra_vs_greedy_usd"
    GEM_TERMINAL_SPEND: Final = "gem_terminal_spend"


class CalibrationKey:
    """Keys of ``worlds.calibration_report``."""

    ORACLE_GEM_SPEND: Final = "oracle_gem_spend"
    PRIOR_MEAN_GEM_SPEND: Final = "prior_mean_gem_spend"
    ORACLE_WAVE_REVENUE: Final = "oracle_wave_revenue"
    GEM_FUNDED_THRESHOLD: Final = "gem_funded_threshold"
    GEM_PARKED_THRESHOLD: Final = "gem_parked_threshold"
    TRUE_GEM_BETA: Final = "true_gem_beta"
    BELIEVED_GEM_BETA: Final = "believed_gem_beta"
    ORACLE_WAVE_REVENUE_POST: Final = "oracle_wave_revenue_post"
    ORACLE_GEM_SPEND_POST: Final = "oracle_gem_spend_post"


class BauKey:
    """Keys of ``data/bau_numbers.json`` and of ``bau.optimizer_capture``."""

    META: Final = "meta"
    PROVENANCE: Final = "provenance"
    ORACLE_CAPTURE_PCT: Final = "oracle_capture_pct"
    MISSING_PCT: Final = "missing_pct"
    MISSING_USD: Final = "missing_usd"
    MISSING_USD_M: Final = "missing_usd_M"
    MAD_VS_ORACLE: Final = "mad_vs_oracle"
    ALLOC_WEEKLY: Final = "alloc_weekly"
    LAMBDA_REL_WIDTH: Final = "lambda_rel_width"
    WIDTH_RATIO_WORST_BEST: Final = "width_ratio_worst_best"
    MASTER_SEED: Final = "master_seed"
    DIVERGENCES: Final = "divergences"


class OpeKey:
    """Keys of ``data/ope/ope_numbers.json``."""

    PROVENANCE: Final = "provenance"
    BEHAVIOR: Final = "behavior"
    N_REPLICATIONS: Final = "n_replications"
    TRUE_VALUE: Final = "true_value"
    IPS_MEAN: Final = "ips_mean"
    IPS_STD: Final = "ips_std"
    DR_MEAN: Final = "dr_mean"
    DR_STD: Final = "dr_std"
    SPREAD_RATIO: Final = "spread_ratio"
    IPS_RAW_MEAN: Final = "ips_raw_mean"
    IPS_RAW_STD: Final = "ips_raw_std"
    DR_RAW_MEAN: Final = "dr_raw_mean"
    DR_RAW_STD: Final = "dr_raw_std"
    MATCHED_MEAN: Final = "matched_mean"
    MATCHED_MIN: Final = "matched_min"
    ZERO_MATCH_RUNS: Final = "zero_match_runs"
    MAX_WEIGHT: Final = "max_weight"
    DR_ERROR_PCT: Final = "dr_error_pct"


class FigureName:
    """File stems of the fourteen figures the white paper embeds."""

    SATURATION_CURVES: Final = "saturation_curves"
    POLICY_COMPARISON: Final = "policy_comparison"
    AIMED_VS_UNAIMED: Final = "aimed_vs_unaimed"
    REGRET_TRADEOFF: Final = "regret_tradeoff"
    PAYBACK_CURVE: Final = "payback_curve"
    DOLLARS_PAYBACK: Final = "dollars_payback"
    MOVE_SIZE_ANNEALING: Final = "move_size_annealing"
    GEM_SPEND: Final = "gem_spend"
    EARN_CURVE: Final = "earn_curve"
    DOLLARS_BAR: Final = "dollars_bar"
    SHOCK_TRAJECTORY: Final = "shock_trajectory"
    CURVE_PROBE_SCHEMATIC: Final = "curve_probe_schematic"
    INFORMATIVENESS: Final = "informativeness"
    LEARNING_BAND_COLLAPSE: Final = "learning_band_collapse"


class File:
    """Names of the files that more than one place reads or writes.

    ``SEED_PREFIX`` and ``SEED_GLOB`` name the per-seed pickles
    ``seed_<s>.pkl``. ``ETA_DRAWS_KEY`` is the array name inside the frozen
    move-size draws.
    """

    FLEET_NUMBERS_JSON: Final = "fleet_numbers.json"
    FLEET_NUMBERS_TXT: Final = "fleet_numbers.txt"
    BAU_NUMBERS_JSON: Final = "bau_numbers.json"
    OPE_NUMBERS_JSON: Final = "ope_numbers.json"
    ETA_DRAWS_KEY: Final = "eta_draws"
    SEED_PREFIX: Final = "seed_"
    SEED_GLOB: Final = "seed_*.pkl"


class Dir:
    """Names of the directories that more than one place reads or writes."""

    DATA: Final = "data"
    FLEET: Final = "fleet"
    OPE: Final = "ope"
    DOCS: Final = "docs"
    WHITE_PAPER: Final = "white_paper"
    RESULTS: Final = "results"


class Section:
    """Headings of the white paper that the claims guard uses outside its claim registry.

    ``ABSTRACT`` keys the abstract of the YAML header among the sections.
    """

    ABSTRACT: Final = "Abstract"


class Env:
    """Environment variables the package reads."""

    FAST: Final = "MMM_LOOP_FAST"
