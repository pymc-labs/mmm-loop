import json
d = json.load(open("/home/appuser/sweep20/combined_sweep20.json"))
order = ["greedy", "directed 0.10", "ucb", "thompson", "eps-greedy 0.10", "spread"]
for cfg, v in d.items():
    print("==== %s  (n_seeds=%s)" % (cfg, v["n_seeds"]))
    agg = v["agg"]
    for p in order:
        if p not in agg:
            continue
        a = agg[p]
        print("  %-16s reg%%=%6.2f  extra_vs_greedy=$%12s  beats=%2d/20  gem=%s" % (
            p,
            a["median_regret_pct"],
            format(round(a["median_extra_vs_greedy_usd"]), ","),
            a["n_beats_greedy_earn"],
            a["n_gem_found"],
        ))
