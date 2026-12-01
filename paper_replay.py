"""Part C - replay the four supplied histories (data/paper-games.csv) exactly.

One command:   python paper_replay.py
Writes everything to outputs/paper-replay/.
"""
import csv, os
from fractions import Fraction
from learners import (END, STICK, HIT, ACTION_NAME, ModelBased, MonteCarlo, TD0,
                      QLearning)

OUT = "outputs/paper-replay"
os.makedirs(OUT, exist_ok=True)
LOG = []


def say(*a):
    line = " ".join(str(x) for x in a)
    print(line); LOG.append(line)


# ---------------- load fixed input (no random dealing) --------------------
with open("data/states.csv") as f:
    STATES = {r["label"]: (int(r["player_sum"]), int(r["dealer_showing"]), int(r["usable_ace"]))
              for r in csv.DictReader(f)}
LABELS = sorted(STATES)
games = {}
with open("data/paper-games.csv") as f:
    for r in csv.DictReader(f):
        g, step = int(r["game"]), int(r["step"])
        s2 = r["next_state"]
        games.setdefault(g, []).append((step, r["state"], int(r["action"]), float(r["reward"]), s2))
for g in games:
    games[g].sort()
GAMES = [[(s, a, r, s2) for (_, s, a, r, s2) in games[g]] for g in sorted(games)]
for g, ep in enumerate(GAMES, 1):
    assert ep[-1][3] == END and all(t[3] != END for t in ep[:-1])
ALPHA, GAMMA = 0.1, 1.0


def policy(label):                      # hit below 20, stick at 20 or 21
    return HIT if STATES[label][0] < 20 else STICK


def nm(a):
    return ACTION_NAME[a]


RESULTS = {}                            # key -> program value (float)

say("Fixed policy: hit below 20, stick at 20/21.  alpha =", ALPHA, " gamma =", GAMMA)
say("States:", {k: v for k, v in STATES.items()})
say("Policy:", {k: nm(policy(k)) for k in LABELS})

# ======================= 1. model-based =====================================
say("\n=== 1. MODEL-BASED LEARNING ===")
mb = ModelBased(GAMMA)
for ep in GAMES:
    for (s, a, r, s2) in ep:
        mb.observe(s, a, r, s2)
say("Counts n(s,a,s'), n(s,a), T = n(s,a,s')/n(s,a), R = mean reward")
for (s, a, s2, n, tot, T, R) in sorted(mb.model_rows(), key=lambda x: (x[0], x[2])):
    say(f"  ({s}, {nm(a)}, {s2}): n={n}  n(s,a)={tot}  T={n}/{tot}={T:.6f}  R={R:.6f}")
    RESULTS[f"model_based|count({s};{nm(a)};{s2})"] = n
    RESULTS[f"model_based|T({s};{nm(a)};{s2})"] = T
    RESULTS[f"model_based|R({s};{nm(a)};{s2})"] = R
ev = mb.evaluate(policy, sweeps=2)
for k, V in enumerate(ev["history"], 1):
    say(f"  V{k}: " + "  ".join(f"{s}={V[s]:.6f}" for s in LABELS))
    for s in LABELS:
        RESULTS[f"model_based|V{k}({s})"] = V[s]
say("  missing (policy action never observed):", sorted(ev["missing"]) or "none",
    "| affected by missing successor:", sorted(ev["affected"]) or "none")
say("  other (state, action) pairs are unobserved: A-stick, B-hit, C-stick, D-stick, E-hit")

# ======================= 2. Monte Carlo =====================================
say("\n=== 2. DIRECT EVALUATION (every-visit Monte Carlo) ===")
mc = MonteCarlo(GAMMA)
for g, ep in enumerate(GAMES, 1):
    rets = mc.process_episode(ep)
    for i, (s, G) in enumerate(rets, 1):
        say(f"  game {g} step {i}: state {s}  return G = {G:+.6f}")
        RESULTS[f"monte_carlo|return(g{g}.s{i} {s})"] = G
say("  state: count, sum of returns, average")
for s in LABELS:
    say(f"  {s}: n={mc.n[s]}  sum={mc.sum[s]:+.6f}  avg={mc.value(s):+.6f}")
    RESULTS[f"monte_carlo|count({s})"] = mc.n[s]
    RESULTS[f"monte_carlo|avg({s})"] = mc.value(s)

# ======================= 3. TD(0) ===========================================
say("\n=== 3. TD(0)  (V0 = 0, update after every transition, values kept across passes) ===")
td = TD0(ALPHA, GAMMA)
for p in (1, 2):
    say(f" pass {p}")
    for g, ep in enumerate(GAMES, 1):
        for i, (s, a, r, s2) in enumerate(ep, 1):
            old, succ, target, new = td.update(s, r, s2)
            say(f"  g{g}.s{i}  V({s}) old={old:+.6f}  r={r:+.0f}  V({s2})={succ:+.6f}  "
                f"target={target:+.6f}  new={new:+.6f}")
            RESULTS[f"td0|pass{p} g{g}.s{i} new V({s})"] = new
    say("  after pass:", "  ".join(f"{s}={td.V[s]:+.6f}" for s in LABELS))
for s in LABELS:
    RESULTS[f"td0|final V({s})"] = td.V[s]

# ======================= 4. Q-learning ======================================
say("\n=== 4. Q-LEARNING  (fresh zero table, max over BOTH actions) ===")
ql = QLearning(ALPHA, GAMMA)
for p in (1, 2):
    say(f" pass {p}")
    for g, ep in enumerate(GAMES, 1):
        for i, (s, a, r, s2) in enumerate(ep, 1):
            old, succ, target, new = ql.update(s, a, r, s2)
            say(f"  g{g}.s{i}  Q({s},{nm(a)}) old={old:+.6f}  r={r:+.0f}  maxQ({s2})={succ:+.6f}  "
                f"target={target:+.6f}  new={new:+.6f}")
            RESULTS[f"q_learning|pass{p} g{g}.s{i} new Q({s};{nm(a)})"] = new
say(" final Q-table and greedy action")
for s in LABELS:
    qs, qh = ql.Q[(s, STICK)], ql.Q[(s, HIT)]
    RESULTS[f"q_learning|final Q({s};stick)"] = qs
    RESULTS[f"q_learning|final Q({s};hit)"] = qh
    greedy = "tie (stick = hit)" if qs == qh else ("hit" if qh > qs else "stick")
    say(f"  {s}: Q(stick)={qs:+.6f} [n={ql.N[(s, STICK)]}]  Q(hit)={qh:+.6f} [n={ql.N[(s, HIT)]}]  greedy: {greedy}")

# ======================= compare with paper =================================
rows, bad = [], 0
with open("paper/paper_expected.csv") as f:
    for r in csv.DictReader(f):
        key = f"{r['method']}|{r['item']}"
        paper = Fraction(r["paper_result"])
        prog = RESULTS[key]
        diff = float(prog) - float(paper)
        ok = abs(diff) < 1e-9
        bad += (not ok)
        rows.append((r["method"], r["item"], r["paper_result"], f"{prog:.10g}", f"{diff:.2e}",
                     "match" if ok else "DIFFERENT"))
unmatched = set(RESULTS) - {f"{m}|{i}" for m, i, *_ in rows}
say(f"\n=== PAPER vs PROGRAM: {len(rows)} compared values, {bad} differences, "
    f"{len(unmatched)} program values without a paper entry ===")
for u in sorted(unmatched):
    say("  not in paper table:", u, RESULTS[u])
with open(f"{OUT}/paper_vs_program.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method", "state_or_pair / sweep / pass / update", "paper_result", "program_result",
                "difference", "status"])
    w.writerows(rows)
with open(f"{OUT}/paper_vs_program.md", "w") as f:
    f.write("| Method | State / action, sweep / pass / update | Paper result | Program result | Difference | Status |\n")
    f.write("| --- | --- | ---: | ---: | ---: | --- |\n")
    for r in rows:
        f.write("| " + " | ".join(r) + " |\n")
with open(f"{OUT}/replay_log.txt", "w") as f:
    f.write("\n".join(LOG) + "\n")
say("saved outputs/paper-replay/{replay_log.txt,paper_vs_program.csv,paper_vs_program.md}")
raise SystemExit(1 if bad else 0)
