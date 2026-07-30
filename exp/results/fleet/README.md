# Raw fleet: 3 worlds x 8 policies x 20 seeds (2026-07-28)

`mmm_fleet_raw_20260728.tar.gz` (md5 `567717a116534e97deaf544c6684a27e`, 4.5 MB)
holds every per-seed record behind the paper's stationary, hidden-gem and
market-shock numbers, so any chart can be rebuilt without re-running the sweep.

    tar xzf mmm_fleet_raw_20260728.tar.gz -C /tmp     # -> /tmp/results/{stationary,gem,shock}/seed_*.pkl
    MMM_FLEET_ROOT=/tmp/results python exp/fleet_report.py
    MMM_FLEET_ROOT=/tmp/results python exp/move_size_panel.py

Each pickle is `{policy_label: run_record}` for the eight canonical policies.
A run record carries, per wave: `spend`, `revenue`, `regret`, `cum_regret`,
`ci_lambda` (94% interval widths), `decision_ok`, the exploration log
(`eps_t`, `explored`, `move`, `u_t`), the observation log (`x_log`, `y_log`),
and, in the shock world, the moving `oracle` path.

Provenance: run on Fly app `mmm-9eb4b742` from `exp/world_worker.py` with the
dispatch in `exp/policy_engine.py`, `tune=draws=200`, 4 chains, 52 waves.
