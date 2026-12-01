"""Part D - learn Blackjack from simulated games.

    python simulate.py            # everything (fixed-policy evaluation, Q-learning, evaluation, plots)

Writes to outputs/fixed-policy, outputs/qlearning, outputs/summary, outputs/plots.
"""
import csv, os, sys, time, json
import numpy as np
from blackjack_env import make_env
from learners import END, STICK, HIT, ACTIONS, ACTION_NAME, ModelBased, MonteCarlo, TD0, QLearning

ALPHA, GAMMA = 0.1, 1.0
SEEDS = (11, 22, 33)
EVAL_SEEDS = {11: 1011, 22: 1022, 33: 1033}
CHECKPOINTS = (100, 1000, 10000)
FIXED_GAMES, TRAIN_GAMES, EVAL_GAMES, BLOCK = 10000, 50000, 10000, 1000
MAX_ACTIONS = 100
TOL, MAX_SWEEPS = 1e-6, 10000
ACTION_RNG_OFFSET = 10_000   # action generator seed = env seed + 10000 (keeps it independent of the env stream)

FP, QL, SM, PL = "outputs/fixed-policy", "outputs/qlearning", "outputs/summary", "outputs/plots"
for d in (FP, QL, SM, PL):
    os.makedirs(d, exist_ok=True)


def fixed_policy(s):
    return HIT if s[0] < 20 else STICK


def obs_t(o):
    return (int(o[0]), int(o[1]), int(o[2]))


def play_game(env, choose, on_step=None):
    """Play one game. choose(state)->action. Returns (transitions, cutoff).
    transitions: dicts with raw obs/next obs plus the learner's next state (END at terminal)."""
    obs, _ = env.reset()
    s = obs_t(obs)
    trs = []
    for step in range(1, MAX_ACTIONS + 1):
        a = choose(s)
        nobs, r, term, trunc, _ = env.step(a)
        ns_raw = obs_t(nobs)
        done = bool(term or trunc)
        t = dict(step=step, s=s, a=a, r=float(r), ns_raw=ns_raw,
                 ns=END if done else ns_raw, done=done)
        trs.append(t)
        if on_step is not None:
            on_step(t)          # online learning: update right after each transition
        if done:
            return trs, False
        s = ns_raw
    return trs, True   # 100-action safety limit hit: cut-off


def first_reset(env, seed):
    obs, _ = env.reset(seed=seed)
    return obs


def play_games(env, choose, n, seed, on_step=None):
    """n games; env seeded at the first reset only.  The first game's reset is done by play_game,
    so we seed with a throw-away-free trick: reset(seed) then replay that observation."""
    obs0 = first_reset(env, seed)
    first = [True]
    orig_reset = env.reset

    class _Wrap:
        def reset(self_inner):
            if first[0]:
                first[0] = False
                return obs0, {}
            return orig_reset()

        def step(self_inner, a):
            return env.step(a)
    w = _Wrap()
    for _ in range(n):
        yield play_game(w, choose, on_step)


# ============================================================================
# A. Fixed policy: collect games, log, feed three evaluators
# ============================================================================
def grid_states(ace):
    lo = 12 if ace else 4
    return [(p, d, ace) for p in range(lo, 22) for d in range(1, 11)]


def snapshot(mb, mc, td, nvis, games):
    ev = mb.evaluate(fixed_policy, tol=TOL, max_sweeps=MAX_SWEEPS)
    rows = []
    for s in sorted(nvis):
        rows.append(dict(
            player_sum=s[0], dealer=s[1], usable_ace=s[2], visits=nvis[s],
            mb_value=(None if s in ev["missing"] else ev["V"][s]),
            mb_affected=int(s in ev["affected"]), mb_missing=int(s in ev["missing"]),
            mc_value=mc.value(s), mc_count=mc.n[s],
            td_value=(td.V[s] if td.n[s] else None), td_updates=td.n[s]))
    return rows, ev


def fmt(x, nd=3):
    return "·" if x is None else f"{x:+.{nd}f}"


def write_grids(path, rows, games, seed, ev):
    by = {(r["player_sum"], r["dealer"], r["usable_ace"]): r for r in rows}
    with open(path, "w") as f:
        f.write(f"# Fixed policy (hit below 20) - seed {seed}, after {games} games\n\n")
        f.write(f"Model-based evaluation: {ev['sweeps']} synchronous sweeps, converged={ev['converged']}, "
                f"last max change={ev['delta']:.2e}; states with unobserved policy action: "
                f"{len(ev['missing'])}; values affected by missing successors: {len(ev['affected'])}.\n\n")
        f.write("Rows = player sum, columns = dealer showing card (1 = ace). `·` = never observed "
                "(no estimate; NOT a zero estimate).\n")
        for ace in (0, 1):
            name = "usable ace" if ace else "no usable ace"
            for label, key, cnt in (("Model-based V", "mb_value", None), ("Monte Carlo V", "mc_value", None),
                                    ("TD(0) V", "td_value", None), ("Visit count", "visits", True)):
                f.write(f"\n## {label} - {name}\n\n| sum \\ dealer | " +
                        " | ".join(str(d) for d in range(1, 11)) + " |\n|---|" + "---:|" * 10 + "\n")
                for p in range(12 if ace else 4, 22):
                    cells = []
                    for d in range(1, 11):
                        r = by.get((p, d, ace))
                        if r is None:
                            cells.append("·")
                        elif cnt:
                            cells.append(str(r["visits"]))
                        else:
                            cells.append(fmt(r[key]))
                    f.write(f"| {p} | " + " | ".join(cells) + " |\n")


def run_fixed_policy(env, seed):
    mb, mc, td = ModelBased(GAMMA), MonteCarlo(GAMMA), TD0(ALPHA, GAMMA)
    nvis, cutoffs, results = {}, 0, {}
    log_path = f"{FP}/games_seed{seed}.csv"
    with open(log_path, "w", newline="") as lf:
        w = csv.writer(lf)
        w.writerow(["seed", "game", "step", "player_sum", "dealer_card", "usable_ace", "action", "reward",
                    "next_player_sum", "next_dealer_card", "next_usable_ace", "terminal"])
        for g, (trs, cut) in enumerate(play_games(env, fixed_policy, FIXED_GAMES, seed), 1):
            for t in trs:
                w.writerow([seed, g, t["step"], *t["s"], t["a"], t["r"], *t["ns_raw"], int(t["done"])])
            if cut:
                cutoffs += 1       # not a win/loss/draw and not a complete MC return -> excluded
                continue
            ep = [(t["s"], t["a"], t["r"], t["ns"]) for t in trs]
            for (s, a, r, s2) in ep:
                mb.observe(s, a, r, s2)
                td.update(s, r, s2)
                nvis[s] = nvis.get(s, 0) + 1
            mc.process_episode(ep)
            if g in CHECKPOINTS:
                rows, ev = snapshot(mb, mc, td, nvis, g)
                results[g] = (rows, ev)
                with open(f"{FP}/estimates_seed{seed}_games{g}.csv", "w", newline="") as f:
                    cw = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    cw.writeheader(); cw.writerows(rows)
                write_grids(f"{FP}/value_tables_seed{seed}_games{g}.md", rows, g, seed, ev)
    # model (counts) at 10,000
    with open(f"{FP}/model_seed{seed}_games{FIXED_GAMES}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["player_sum", "dealer", "usable_ace", "action", "next_state", "count", "n_sa", "T", "mean_reward"])
        for (s, a, s2, n, tot, T, R) in sorted(mb.model_rows(), key=lambda x: (x[0], x[1], str(x[2]))):
            w.writerow([*s, ACTION_NAME[a], s2 if s2 == END else f"{s2[0]}-{s2[1]}-{s2[2]}", n, tot, T, R])
    return results, cutoffs


# ============================================================================
# B. Q-learning
# ============================================================================
def train_q(env, seed, eps):
    q = QLearning(ALPHA, GAMMA)
    rng = np.random.default_rng(seed + ACTION_RNG_OFFSET)
    blocks, cur = [], dict(w=0, l=0, d=0, r=0.0, n=0)
    cutoffs = 0

    def choose(s):
        return q.choose(s, eps, rng)

    def on_step(t):
        q.update(t["s"], t["a"], t["r"], t["ns"])

    for g, (trs, cut) in enumerate(play_games(env, choose, TRAIN_GAMES, seed, on_step), 1):
        if cut:
            cutoffs += 1
        else:
            R = trs[-1]["r"]
            cur["w"] += R > 0; cur["l"] += R < 0; cur["d"] += R == 0; cur["r"] += R; cur["n"] += 1
        if g % BLOCK == 0:
            blocks.append(dict(cur, games_end=g)); cur = dict(w=0, l=0, d=0, r=0.0, n=0)
    return q, blocks, cutoffs


def evaluate_policy(env, choose, eval_seed):
    w = l = d = cut = 0
    tot = 0.0
    for trs, c in play_games(env, choose, EVAL_GAMES, eval_seed):
        if c:
            cut += 1; continue
        R = trs[-1]["r"]
        w += R > 0; l += R < 0; d += R == 0; tot += R
    n = w + l + d
    return dict(wins=int(w), losses=int(l), draws=int(d), cutoffs=cut, mean=tot / n if n else float("nan"), n=n)


def save_q(q, seed, eps):
    tag = f"seed{seed}_eps{eps}"
    states = sorted({s for (s, a) in q.Q})
    rows = []
    for s in states:
        q0, q1 = q.Q[(s, STICK)], q.Q[(s, HIT)]
        n0, n1 = q.N[(s, STICK)], q.N[(s, HIT)]
        greedy = "tie" if q0 == q1 else ("hit" if q1 > q0 else "stick")
        rows.append(dict(player_sum=s[0], dealer=s[1], usable_ace=s[2], Q_stick=q0, Q_hit=q1,
                         N_stick=n0, N_hit=n1, greedy=greedy))
    with open(f"{QL}/qtable_{tag}.csv", "w", newline="") as f:
        cw = csv.DictWriter(f, fieldnames=list(rows[0].keys())); cw.writeheader(); cw.writerows(rows)
    by = {(r["player_sum"], r["dealer"], r["usable_ace"]): r for r in rows}
    with open(f"{QL}/policy_{tag}.md", "w") as f:
        f.write(f"# Greedy policy, training seed {seed}, epsilon {eps}, {TRAIN_GAMES} games\n\n"
                "H = hit, S = stick, T = exact tie (random at play time), `·` = state never seen. "
                "Rows = player sum, columns = dealer showing (1 = ace).\n")
        for ace in (0, 1):
            f.write(f"\n## {'usable ace' if ace else 'no usable ace'}\n\n| sum \\ dealer | " +
                    " | ".join(map(str, range(1, 11))) + " |\n|---|" + "---|" * 10 + "\n")
            for p in range(12 if ace else 4, 22):
                cells = []
                for dd in range(1, 11):
                    r = by.get((p, dd, ace))
                    cells.append("·" if r is None else {"hit": "H", "stick": "S", "tie": "T"}[r["greedy"]])
                f.write(f"| {p} | " + " | ".join(cells) + " |\n")
        f.write("\n### Total visits (N_stick + N_hit)\n")
        for ace in (0, 1):
            f.write(f"\n#### {'usable ace' if ace else 'no usable ace'}\n\n| sum \\ dealer | " +
                    " | ".join(map(str, range(1, 11))) + " |\n|---|" + "---:|" * 10 + "\n")
            for p in range(12 if ace else 4, 22):
                cells = []
                for dd in range(1, 11):
                    r = by.get((p, dd, ace))
                    cells.append("·" if r is None else str(r["N_stick"] + r["N_hit"]))
                f.write(f"| {p} | " + " | ".join(cells) + " |\n")
    return by


def table_policy(by):
    return lambda s: by.get(s)


def frozen_choose(q, rng):
    return lambda s: q.greedy(s, rng)


# ============================================================================
def main():
    t0 = time.time()
    env, desc = make_env(True)
    print("environment:", desc)
    meta = dict(environment=desc, python=sys.version.split()[0], numpy=np.__version__)
    try:
        import gymnasium; meta["gymnasium"] = gymnasium.__version__
    except Exception:
        meta["gymnasium"] = None
    import matplotlib; meta["matplotlib"] = matplotlib.__version__
    json.dump(meta, open(f"{SM}/versions.json", "w"), indent=2)

    # ---------- fixed policy ----------
    fixed_results, fixed_cut = {}, {}
    for seed in SEEDS:
        env, _ = make_env(True)
        fixed_results[seed], fixed_cut[seed] = run_fixed_policy(env, seed)
        print(f"fixed policy seed {seed}: done, cut-offs={fixed_cut[seed]}  ({time.time()-t0:.0f}s)")
    summarize_fixed(fixed_results, fixed_cut)

    # ---------- Q-learning ----------
    qs, blocks, qcut = {}, {}, {}
    for eps in (0.2, 0.0):
        for seed in SEEDS:
            env, _ = make_env(True)
            q, bl, cu = train_q(env, seed, eps)
            qs[(seed, eps)], blocks[(seed, eps)], qcut[(seed, eps)] = q, bl, cu
            save_q(q, seed, eps)
            with open(f"{QL}/training_blocks_seed{seed}_eps{eps}.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["block_end_game", "games_counted", "wins", "losses", "draws", "mean_reward"])
                for b in bl:
                    w.writerow([b["games_end"], b["n"], int(b["w"]), int(b["l"]), int(b["d"]),
                                b["r"] / b["n"] if b["n"] else ""])
            print(f"Q-learning seed {seed} eps {eps}: done, cut-offs={cu}, states={len({s for s,_ in q.Q})}  ({time.time()-t0:.0f}s)")

    # ---------- evaluation ----------
    ev_rows = []
    for seed in SEEDS:
        es = EVAL_SEEDS[seed]
        env, _ = make_env(True)
        base = evaluate_policy(env, fixed_policy, es)
        ev_rows.append((seed, "fixed hit-below-20", es, base))
        for eps in (0.2, 0.0):
            env, _ = make_env(True)
            rng = np.random.default_rng(es + ACTION_RNG_OFFSET)
            res = evaluate_policy(env, frozen_choose(qs[(seed, eps)], rng), es)
            ev_rows.append((seed, f"Q-learning, trained with epsilon={eps} (greedy, frozen)", es, res))
    write_eval(ev_rows, qcut, fixed_cut)
    make_plots(blocks, qs, ev_rows, fixed_results)
    print(f"total time {time.time()-t0:.0f}s")


def write_eval(ev_rows, qcut, fixed_cut):
    with open(f"{SM}/evaluation_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["training_seed", "policy_epsilon", "evaluation_seed", "wins", "losses", "draws",
                    "cutoffs", "mean_reward"])
        for seed, name, es, r in ev_rows:
            w.writerow([seed, name, es, r["wins"], r["losses"], r["draws"], r["cutoffs"], f"{r['mean']:.4f}"])
    with open(f"{SM}/evaluation_results.md", "w") as f:
        f.write("| Training seed | Policy / epsilon | Evaluation seed | Wins | Losses | Draws | Cut-offs | Mean reward |\n"
                "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |\n")
        for seed, name, es, r in ev_rows:
            f.write(f"| {seed} | {name} | {es} | {r['wins']} | {r['losses']} | {r['draws']} | "
                    f"{r['cutoffs']} | {r['mean']:+.4f} |\n")
        f.write("\nMean over the three seeds:\n\n| Policy | Mean reward (avg of 3 seeds) |\n| --- | ---: |\n")
        names = sorted({n for _, n, _, _ in ev_rows})
        for n in names:
            vals = [r["mean"] for _, nn, _, r in ev_rows if nn == n]
            f.write(f"| {n} | {np.mean(vals):+.4f} |\n")
        f.write("\nDifference to the fixed baseline, same seed (Q-learning minus baseline):\n\n"
                "| Training seed | epsilon=0.2 | epsilon=0 |\n| --- | ---: | ---: |\n")
        for seed in SEEDS:
            b = [r for s, n, _, r in ev_rows if s == seed and n.startswith("fixed")][0]["mean"]
            e2 = [r for s, n, _, r in ev_rows if s == seed and "epsilon=0.2" in n][0]["mean"]
            e0 = [r for s, n, _, r in ev_rows if s == seed and "epsilon=0.0" in n][0]["mean"]
            f.write(f"| {seed} | {e2-b:+.4f} | {e0-b:+.4f} |\n")
        f.write("\nCut-offs (100-action safety limit): training "
                + ", ".join(f"seed {s}/eps {e}: {c}" for (s, e), c in sorted(qcut.items()))
                + "; fixed-policy collection " + ", ".join(f"seed {s}: {c}" for s, c in fixed_cut.items())
                + ".\n")


def summarize_fixed(results, cut):
    """Agreement between methods and a frequent-vs-rare state comparison."""
    with open(f"{SM}/fixed_policy_summary.md", "w") as f:
        f.write("# Fixed policy (hit below 20): model-based vs Monte Carlo vs TD(0)\n\n")
        f.write("Cut-offs during collection: " + ", ".join(f"seed {s}: {c}" for s, c in cut.items()) + "\n\n")
        f.write("## Model-based policy evaluation convergence\n\n| Seed | Games | Observed states | Sweeps | Converged | "
                "Missing (policy action unobserved) | Affected by missing successor |\n| --- | ---: | ---: | ---: | --- | ---: | ---: |\n")
        for seed in SEEDS:
            for g in CHECKPOINTS:
                rows, ev = results[seed][g]
                f.write(f"| {seed} | {g} | {len(rows)} | {ev['sweeps']} | {ev['converged']} | {len(ev['missing'])} | {len(ev['affected'])} |\n")
        f.write("\n## Average absolute difference between methods (states with at least 30 visits)\n\n"
                "| Seed | Games | #states | MB vs MC | MB vs TD | MC vs TD |\n| --- | ---: | ---: | ---: | ---: | ---: |\n")
        for seed in SEEDS:
            for g in CHECKPOINTS:
                rows, _ = results[seed][g]
                rr = [r for r in rows if r["visits"] >= 30 and r["mb_value"] is not None and r["td_value"] is not None]
                if not rr:
                    f.write(f"| {seed} | {g} | 0 | - | - | - |\n"); continue
                a = np.mean([abs(r["mb_value"] - r["mc_value"]) for r in rr])
                b = np.mean([abs(r["mb_value"] - r["td_value"]) for r in rr])
                c = np.mean([abs(r["mc_value"] - r["td_value"]) for r in rr])
                f.write(f"| {seed} | {g} | {len(rr)} | {a:.4f} | {b:.4f} | {c:.4f} |\n")
        for seed in SEEDS:
            rows10 = results[seed][CHECKPOINTS[-1]][0]
            cand = [r for r in rows10 if 12 <= r["player_sum"] <= 21]
            freq = sorted(cand, key=lambda r: -r["visits"])[:3]
            rare = sorted([r for r in cand], key=lambda r: (r["visits"], r["player_sum"], r["dealer"]))[:3]
            f.write(f"\n## Seed {seed}: frequently vs rarely visited states (selected at 10,000 games)\n\n"
                    "| Kind | State (sum, dealer, ace) | Games | visits | Model-based | Monte Carlo | TD(0) |\n"
                    "| --- | --- | ---: | ---: | ---: | ---: | ---: |\n")
            for kind, sel in (("frequent", freq), ("rare", rare)):
                for r in sel:
                    key = (r["player_sum"], r["dealer"], r["usable_ace"])
                    for g in CHECKPOINTS:
                        rr = {(x["player_sum"], x["dealer"], x["usable_ace"]): x for x in results[seed][g][0]}.get(key)
                        if rr is None:
                            f.write(f"| {kind} | {key} | {g} | 0 | · | · | · |\n")
                        else:
                            mbv = rr["mb_value"]
                            f.write(f"| {kind} | {key} | {g} | {rr['visits']} | {fmt(mbv)}{'*' if rr['mb_affected'] else ''} | "
                                    f"{fmt(rr['mc_value'])} | {fmt(rr['td_value'])} |\n")
        f.write("\n`·` = never observed at that checkpoint (no estimate).  `*` = affected by missing successor.\n")


def make_plots(blocks, qs, ev_rows, fixed_results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # training curves + evaluation (kept visually separate)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw=dict(width_ratios=[2.2, 1]))
    colors = {11: "tab:blue", 22: "tab:orange", 33: "tab:green"}
    for eps, ls in ((0.2, "-"), (0.0, "--")):
        for seed in SEEDS:
            bl = blocks[(seed, eps)]
            ax[0].plot([b["games_end"] for b in bl], [b["r"] / b["n"] for b in bl], ls, color=colors[seed],
                       lw=1, label=f"seed {seed}, eps {eps}")
    ax[0].set_title("TRAINING: mean reward per block of 1,000 games\n(epsilon-greedy play, learning on)")
    ax[0].set_xlabel("training games"); ax[0].set_ylabel("mean reward"); ax[0].legend(fontsize=7, ncol=2)
    ax[0].grid(alpha=.3)
    names = ["fixed hit-below-20", "Q-learning, trained with epsilon=0.2 (greedy, frozen)",
             "Q-learning, trained with epsilon=0.0 (greedy, frozen)"]
    short = ["baseline", "Q eps=0.2", "Q eps=0"]
    width = 0.25
    for j, (n, sh) in enumerate(zip(names, short)):
        vals = [[r["mean"] for s, nn, _, r in ev_rows if s == seed and nn == n][0] for seed in SEEDS]
        ax[1].bar(np.arange(3) + (j - 1) * width, vals, width, label=sh)
    ax[1].set_xticks(range(3)); ax[1].set_xticklabels([f"eval seed {EVAL_SEEDS[s]}" for s in SEEDS], fontsize=8)
    ax[1].set_title("EVALUATION: frozen greedy policies,\n10,000 new games, no learning")
    ax[1].set_ylabel("mean reward"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3, axis="y")
    ax[1].axhline(0, color="k", lw=.5)
    fig.tight_layout(); fig.savefig(f"{PL}/training_and_evaluation.png", dpi=130); plt.close(fig)

    # greedy policies
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#dddddd", "#4c8bf5", "#f5a742", "#bbbbbb"])  # unseen, stick, hit, tie
    for eps in (0.2, 0.0):
        fig, axs = plt.subplots(2, 3, figsize=(13, 9))
        for j, seed in enumerate(SEEDS):
            q = qs[(seed, eps)]
            for i, ace in enumerate((0, 1)):
                lo = 12 if ace else 4
                M = np.zeros((22 - lo, 10))
                for pi, p in enumerate(range(lo, 22)):
                    for d in range(1, 11):
                        s = (p, d, ace)
                        if (s, STICK) not in q.Q and (s, HIT) not in q.Q:
                            M[pi, d - 1] = 0
                        else:
                            q0, q1 = q.Q[(s, STICK)], q.Q[(s, HIT)]
                            M[pi, d - 1] = 3 if q0 == q1 else (2 if q1 > q0 else 1)
                a = axs[i, j]
                a.imshow(M, cmap=cmap, vmin=0, vmax=3, origin="lower", aspect="auto")
                a.set_xticks(range(10)); a.set_xticklabels(range(1, 11))
                a.set_yticks(range(22 - lo)); a.set_yticklabels(range(lo, 22))
                a.set_xlabel("dealer showing (1 = ace)"); a.set_ylabel("player sum")
                a.set_title(f"seed {seed}, eps {eps}, {'USABLE ace' if ace else 'no usable ace'}")
        fig.suptitle("Greedy policy: blue = stick, orange = hit, grey = tie, light = unseen", y=0.995)
        fig.tight_layout(); fig.savefig(f"{PL}/policy_eps{eps}.png", dpi=110); plt.close(fig)

    # value estimates, seed 11, 10,000 games
    rows, _ = fixed_results[11][10000]
    fig, axs = plt.subplots(2, 3, figsize=(13, 8))
    for i, ace in enumerate((0, 1)):
        lo = 12 if ace else 4
        for j, (key, title) in enumerate((("mb_value", "Model-based"), ("mc_value", "Monte Carlo"),
                                          ("td_value", "TD(0)"))):
            M = np.full((22 - lo, 10), np.nan)
            for r in rows:
                if r["usable_ace"] == ace and r[key] is not None:
                    M[r["player_sum"] - lo, r["dealer"] - 1] = r[key]
            a = axs[i, j]
            im = a.imshow(M, origin="lower", aspect="auto", vmin=-1, vmax=1, cmap="RdYlGn")
            a.set_xticks(range(10)); a.set_xticklabels(range(1, 11))
            a.set_yticks(range(22 - lo)); a.set_yticklabels(range(lo, 22))
            a.set_title(f"{title}, {'usable ace' if ace else 'no usable ace'}")
            a.set_xlabel("dealer showing"); a.set_ylabel("player sum")
            fig.colorbar(im, ax=a, fraction=.04)
    fig.suptitle("Fixed policy hit-below-20, seed 11, after 10,000 games (white = never observed)")
    fig.tight_layout(); fig.savefig(f"{PL}/fixed_policy_values_seed11.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
