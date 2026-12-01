# HW7 submission — Blackjack

## AI-use declaration

I used **Claude (Anthropic, model Claude Sonnet 5.5, claude.ai chat)** for this homework. Claude produced: the typed paper solutions for Parts A and B (`paper/PAPER_A_B.md`), the Python code (`blackjack_env.py`, `learners.py`, `paper_replay.py`, `simulate.py`, `check_env_clone.py`), the execution of the experiments in its sandbox, and the first draft of this report. The four learning algorithms in `learners.py` are written from scratch (no RL library); Gymnasium is used only to deal and resolve games.
I ran all scripts on my own machine with Gymnasium 1.4.0 (paper replay: 93 values, 0 differences; environment check: 0 mismatches) and checked the outputs against my handwritten paper calculations (`paper/scans/`).

## Setup and reproduction

Versions: **Gymnasium 1.4.0** (`Blackjack-v1`, `natural=False`, `sab=False`); Python, numpy and matplotlib versions are recorded in `outputs/summary/versions.json`. All results in `outputs/` were produced with Gymnasium on my machine. `blackjack_env.py` contains a built-in fallback environment (`LocalBlackjack`) used only when Gymnasium is not installed; `check_env_clone.py` confirmed that it matches Gymnasium 1.4.0 draw by draw (0 mismatches over 6 000 games, seeds 11/22/33).

```
pip install -r requirements.txt        # numpy, matplotlib, gymnasium
python3 check_env_clone.py             # fallback environment vs gymnasium
python3 paper_replay.py                # Part C, ~1 s  -> outputs/paper-replay/
python3 simulate.py                    # Part D, ~2 min with Gymnasium -> outputs/fixed-policy, qlearning, summary, plots
# or everything:  ./run_all.sh
```
Parameters: γ = 1.0, α = 0.1, tables initialised to 0, fixed policy "hit below 20, stick at 20/21", seeds 11/22/33 (training and fixed-policy logs), evaluation seeds 1011/1022/1033, 100-action safety limit. The action generator (exploration and random tie-break) is `numpy.random.default_rng(seed + 10000)`, kept separate from the environment's stream (same raw seed for both would correlate card draws and actions).

## Part A — Count states and actions

Full paper answers (formulas, assumptions, the concrete Durak defense, the tic-tac-toe position and the Nim moves): **`paper/PAPER_A_B.md`, Part A**. Scans of the handwritten originals: `paper/scans/` (committed before the learning code; originals are kept next to any corrections).

| Game | Representation | State-count formula | Type of count | Action representation | Legal actions in the example | Hidden information |
| --- | --- | --- | --- | --- | --- | --- |
| Blackjack | (player sum 12–21, dealer card 1–10, usable ace) | 10 × 10 × 2 = 200 (Q: 400) | part of the observation space (restricted table); not the whole environment | 2 labels: stick, hit | 2 at any decision | dealer's hole card |
| Durak (2p, 36 cards) | own six-card hand (component only) | C(36,6) = 1 947 792; opponent hands C(29,6) = 475 020 | component counts, not total states | one card / pick up / end attack | opening: 6; defense vs 10♣ with the given hand: 4 (A♣, 7♥, Q♥, pick up) | opponent's hand, stock order |
| Tic-tac-toe | 9 squares ∈ {empty, X, O} | 3⁹ = 19 683 | upper bound (reachable = 5 478) | 9 labels | 5 (X to move) | none |
| Nim (2,3,4) | pile sizes + player to move | 60 × 2 = 120 | encoding count (112 reachable) | (pile, number removed): 9 labels | 9 at (2,3,4); 3 at (0,1,2); 0 at terminal | none |

Durak needs by far the largest Q-table; the number of action labels is not the number of legal actions because legality depends on the position.

## Part B — Paper calculations

All four methods with rules, substituted numbers, every intermediate update and the final tables: **`paper/PAPER_A_B.md`, Part B** (scans in `paper/scans/`). Final results: model-based V₂ = (A −1/3, B 0, C 0, D 0, E 0); Monte Carlo averages (A −1/3 [n=3], B 0 [n=2], C 0, D 0, E 0); TD(0) after two passes (A −0.14003, B −0.0181, C 0, D 0, E 0); Q-learning after two passes (Q(A,hit) −0.13922, Q(B,stick) −0.0181, all other entries 0; greedy: A stick, B hit, C/D/E ties).

## Part C — Reproduce the calculations

Run: `python3 paper_replay.py`. Output: `outputs/paper-replay/replay_log.txt` (counts, probabilities, rewards, both sweeps, every return, every TD and Q update, final tables), `outputs/paper-replay/paper_vs_program.{csv,md}` (all 93 values). Result: **93 of 93 values match the paper work, 0 differences** (tolerance 1e-9, full precision kept internally). Selected rows (the complete table is in `outputs/paper-replay/paper_vs_program.md`):

| Method | State / action, sweep / pass / update | Paper result | Program result | Difference | Explanation |
| --- | --- | ---: | ---: | ---: | --- |
| model_based | T(A;hit;B) | 2/3 | 0.6666666667 | 0.00e+00 | none - match |
| model_based | T(A;hit;END) | 1/3 | 0.3333333333 | 0.00e+00 | none - match |
| model_based | V1(A) | -1/3 | -0.3333333333 | 0.00e+00 | none - match |
| model_based | V1(B) | 0 | 0 | 0.00e+00 | none - match |
| model_based | V1(C) | 0 | 0 | 0.00e+00 | none - match |
| model_based | V1(D) | 0 | 0 | 0.00e+00 | none - match |
| model_based | V1(E) | 0 | 0 | 0.00e+00 | none - match |
| model_based | V2(A) | -1/3 | -0.3333333333 | 0.00e+00 | none - match |
| model_based | V2(B) | 0 | 0 | 0.00e+00 | none - match |
| model_based | V2(C) | 0 | 0 | 0.00e+00 | none - match |
| model_based | V2(D) | 0 | 0 | 0.00e+00 | none - match |
| model_based | V2(E) | 0 | 0 | 0.00e+00 | none - match |
| monte_carlo | count(A) | 3 | 3 | 0.00e+00 | none - match |
| monte_carlo | count(B) | 2 | 2 | 0.00e+00 | none - match |
| monte_carlo | count(C) | 1 | 1 | 0.00e+00 | none - match |
| monte_carlo | count(D) | 1 | 1 | 0.00e+00 | none - match |
| monte_carlo | count(E) | 1 | 1 | 0.00e+00 | none - match |
| monte_carlo | avg(A) | -1/3 | -0.3333333333 | 0.00e+00 | none - match |
| monte_carlo | avg(B) | 0 | 0 | 0.00e+00 | none - match |
| monte_carlo | avg(C) | 0 | 0 | 0.00e+00 | none - match |
| monte_carlo | avg(D) | 0 | 0 | 0.00e+00 | none - match |
| monte_carlo | avg(E) | 0 | 0 | 0.00e+00 | none - match |
| td0 | pass1 g1.s1 new V(A) | 0 | 0 | 0.00e+00 | none - match |
| td0 | pass1 g1.s2 new V(B) | 0.1 | 0.1 | 0.00e+00 | none - match |
| td0 | pass1 g2.s1 new V(A) | -0.1 | -0.1 | 0.00e+00 | none - match |
| td0 | pass1 g4.s1 new V(A) | -0.08 | -0.08 | 0.00e+00 | none - match |
| td0 | pass1 g4.s2 new V(B) | -0.01 | -0.01 | -8.67e-18 | none - match |
| td0 | pass2 g1.s1 new V(A) | -0.073 | -0.073 | -1.39e-17 | none - match |
| td0 | pass2 g1.s2 new V(B) | 0.091 | 0.091 | 0.00e+00 | none - match |
| td0 | pass2 g2.s1 new V(A) | -0.1657 | -0.1657 | -2.78e-17 | none - match |
| td0 | pass2 g4.s1 new V(A) | -0.14003 | -0.14003 | -2.78e-17 | none - match |
| td0 | pass2 g4.s2 new V(B) | -0.0181 | -0.0181 | -3.47e-18 | none - match |
| td0 | final V(A) | -0.14003 | -0.14003 | -2.78e-17 | none - match |
| td0 | final V(B) | -0.0181 | -0.0181 | -3.47e-18 | none - match |
| td0 | final V(C) | 0 | 0 | 0.00e+00 | none - match |
| td0 | final V(D) | 0 | 0 | 0.00e+00 | none - match |
| td0 | final V(E) | 0 | 0 | 0.00e+00 | none - match |
| q_learning | pass1 g1.s1 new Q(A;hit) | 0 | 0 | 0.00e+00 | none - match |
| q_learning | pass1 g1.s2 new Q(B;stick) | 0.1 | 0.1 | 0.00e+00 | none - match |
| q_learning | pass1 g2.s1 new Q(A;hit) | -0.1 | -0.1 | 0.00e+00 | none - match |
| q_learning | pass1 g4.s1 new Q(A;hit) | -0.08 | -0.08 | 0.00e+00 | none - match |
| q_learning | pass1 g4.s2 new Q(B;stick) | -0.01 | -0.01 | -8.67e-18 | none - match |
| q_learning | pass2 g1.s1 new Q(A;hit) | -0.072 | -0.072 | -1.39e-17 | none - match |
| q_learning | pass2 g1.s2 new Q(B;stick) | 0.091 | 0.091 | 0.00e+00 | none - match |
| q_learning | pass2 g2.s1 new Q(A;hit) | -0.1648 | -0.1648 | 0.00e+00 | none - match |
| q_learning | pass2 g4.s1 new Q(A;hit) | -0.13922 | -0.13922 | 0.00e+00 | none - match |
| q_learning | pass2 g4.s2 new Q(B;stick) | -0.0181 | -0.0181 | -3.47e-18 | none - match |
| q_learning | final Q(A;stick) | 0 | 0 | 0.00e+00 | none - match |
| q_learning | final Q(A;hit) | -0.13922 | -0.13922 | 0.00e+00 | none - match |
| q_learning | final Q(B;stick) | -0.0181 | -0.0181 | -3.47e-18 | none - match |
| q_learning | final Q(B;hit) | 0 | 0 | 0.00e+00 | none - match |
| q_learning | final Q(C;stick) | 0 | 0 | 0.00e+00 | none - match |
| q_learning | final Q(C;hit) | 0 | 0 | 0.00e+00 | none - match |
| q_learning | final Q(D;stick) | 0 | 0 | 0.00e+00 | none - match |
| q_learning | final Q(D;hit) | 0 | 0 | 0.00e+00 | none - match |
| q_learning | final Q(E;stick) | 0 | 0 | 0.00e+00 | none - match |
| q_learning | final Q(E;hit) | 0 | 0 | 0.00e+00 | none - match |

No discrepancies, so nothing needed correcting; if a correction is ever made, the original paper values stay in `paper/` beside it.

## Part D — Simulated games

### Fixed-policy value estimates

Logs: `outputs/fixed-policy/games_seed{11,22,33}.csv` (seed, game, step, observation, action, reward, next observation, terminal flag; 10 000 games each, no cut-offs). Estimates after 100/1 000/10 000 games with visit counts: `outputs/fixed-policy/estimates_seed*_games*.csv` and the readable grids `outputs/fixed-policy/value_tables_seed*_games*.md` (separate tables for usable ace / no usable ace, per method, plus visit counts and `·` for never-observed states). Learned model: `model_seed*_games10000.csv`. Summary and state comparisons: `outputs/summary/fixed_policy_summary.md`. Plot: `outputs/plots/fixed_policy_values_seed11.png`.

* **Convergence.** Model-based evaluation on the learned model converged in every run (5–12 synchronous sweeps, tolerance 1e-6, limit 10 000 never reached).
* **Missing states.** After 100 games only 96–118 of the 280 reachable decision observations (sums 4–21 without ace: 180; sums 12–21 with ace: 100) had been seen; after 1 000 games 243–247; after 10 000 games all 280 but with very different counts (some with 1–3 visits). Unobserved states have no estimate (shown as `·`; they are not zeros). Because all games were played with the policy that is evaluated, every observed non-terminal successor was itself acted on, so no state had an unobserved policy action and **no value was affected by missing successor information** (0 missing, 0 affected in all nine runs). If a policy action were unobserved, the code marks that state missing and flags every value depending on it.
* **Agreement of the methods** (states with at least 30 visits, mean |difference|, 10 000 games, seeds 11/22/33): model-based vs Monte Carlo 0.033/0.039/0.033; model-based vs TD 0.088/0.088/0.082; Monte Carlo vs TD 0.100/0.106/0.094.
* **Frequently visited states** (e.g. sum 20 vs dealer 10, no ace; 606 visits in seed 11): model-based 0.416, Monte Carlo 0.416, TD 0.439 after 10 000 games; (19, 10) −0.729 / −0.736 / −0.723. The model-based and Monte Carlo values are close and stable. TD with a fixed α = 0.1 is noisier: it averages roughly the last ten updates, so it keeps moving (seed 22, sum 20 vs 10: model-based 0.417, TD 0.094).
* **Rarely visited states** (e.g. soft 12 vs dealer 4, one visit in seed 11): Monte Carlo = the single return (−1.000), model-based −0.666 (pooled with the successor states' estimates), TD −0.074 (one update moves the value only 10 % of the way from 0). With so few visits none of these is reliable; TD is biased toward its initial 0, Monte Carlo is high variance.
* **Why they differ.** Model-based learning estimates T and R and then solves them, pooling the experience of all visits of the successors (data-efficient, but only as good as the counts). Monte Carlo averages complete returns of the visits to each state (unbiased, high variance, needs full games). TD(0) bootstraps from the current successor estimate and updates every step (low variance but biased by initial values and, with constant α, never settles). With more games all three become closer and the estimates for frequent states stabilise; rare states stay uncertain. No exact reference values were available, so agreement among methods is the only check.

### Q-learning and baseline evaluation

| Training seed | Policy / epsilon | Evaluation seed | Wins | Losses | Draws | Cut-offs | Mean reward |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 11 | fixed hit-below-20 | 1011 | 2962 | 6462 | 576 | 0 | -0.3500 |
| 11 | Q-learning, trained with epsilon=0.2 (greedy, frozen) | 1011 | 4163 | 4824 | 1013 | 0 | -0.0661 |
| 11 | Q-learning, trained with epsilon=0.0 (greedy, frozen) | 1011 | 4176 | 4866 | 958 | 0 | -0.0690 |
| 22 | fixed hit-below-20 | 1022 | 2935 | 6481 | 584 | 0 | -0.3546 |
| 22 | Q-learning, trained with epsilon=0.2 (greedy, frozen) | 1022 | 4212 | 4837 | 951 | 0 | -0.0625 |
| 22 | Q-learning, trained with epsilon=0.0 (greedy, frozen) | 1022 | 4264 | 4848 | 888 | 0 | -0.0584 |
| 33 | fixed hit-below-20 | 1033 | 2950 | 6496 | 554 | 0 | -0.3546 |
| 33 | Q-learning, trained with epsilon=0.2 (greedy, frozen) | 1033 | 4252 | 4885 | 863 | 0 | -0.0633 |
| 33 | Q-learning, trained with epsilon=0.0 (greedy, frozen) | 1033 | 4167 | 4885 | 948 | 0 | -0.0718 |

Mean over the three seeds:

| Policy | Mean reward (avg of 3 seeds) |
| --- | ---: |
| Q-learning, trained with epsilon=0.0 (greedy, frozen) | -0.0664 |
| Q-learning, trained with epsilon=0.2 (greedy, frozen) | -0.0640 |
| fixed hit-below-20 | -0.3531 |

Difference to the fixed baseline, same seed (Q-learning minus baseline):

| Training seed | epsilon=0.2 | epsilon=0 |
| --- | ---: | ---: |
| 11 | +0.2839 | +0.2810 |
| 22 | +0.2921 | +0.2962 |
| 33 | +0.2913 | +0.2828 |

Cut-offs (100-action safety limit): training seed 11/eps 0.0: 0, seed 11/eps 0.2: 0, seed 22/eps 0.0: 0, seed 22/eps 0.2: 0, seed 33/eps 0.0: 0, seed 33/eps 0.2: 0; fixed-policy collection seed 11: 0, seed 22: 0, seed 33: 0.

(Q-learning rows: trained 50 000 games per seed, α = 0.1, γ = 1, ε as indicated, then frozen; evaluation uses greedy actions, no exploration, no updates, 10 000 new games with the evaluation environment restarted with the same seed for each policy. Machine-readable: `outputs/summary/evaluation_results.csv`.)

### Plots and learned policies

* Training curves (mean reward per block of 1 000 games, training) and evaluation bars (frozen policies, evaluation) in separate panels: `outputs/plots/training_and_evaluation.png`.
* Greedy hit/stick policy for each seed, usable ace and no usable ace separately: `outputs/plots/policy_eps0.2.png`, `outputs/plots/policy_eps0.0.png`; text tables `outputs/qlearning/policy_seed*_eps*.md` (policy plus total visits per state).
* Q-tables with state-action visit counts: `outputs/qlearning/qtable_seed*_eps*.csv`; per-block training statistics: `outputs/qlearning/training_blocks_seed*_eps*.csv`.
* Fixed-policy estimates: `outputs/plots/fixed_policy_values_seed11.png`.

### Explain your results

**Prediction versus control.** Model-based learning, direct evaluation and TD(0) are *prediction* methods: they evaluate the supplied policy "hit below 20" (they learn state values, and model-based also learns a model of T and R). Q-learning is *control*: it learns action values Q(s, a), chooses actions from them and it is off-policy, because the target uses the maximum over both actions whatever action was actually played.

**Terminal updates.** At a terminal transition the target is just the reward (continuation value 0). That is the only place where real win/loss information enters. Nonterminal hits give reward 0 and bootstrap from the successor, so the information from the end of the game spreads backwards one step per visit (TD/Q), is added directly to every visited state (Monte Carlo) or is propagated by sweeps over the model (model-based). Treating END as a normal state with a nonzero value would corrupt every update.

**Usable aces.** The usable-ace flag changes both the value and the best action. Without a usable ace the learned policies stick on every 17–21 (seed 11, ε = 0.2: all sums ≥ 17, all dealer cards) and hit on most hard 12–16, with some sticks against weak dealer cards (2–6). With a usable ace the policies keep hitting soft hands longer: soft 13–16 hit almost everywhere, soft 17 and 18 hit against several dealer cards, and only soft 20–21 stick almost always. That is what the rules suggest: a soft hand cannot bust on the next card. Differences between hard 12–16 and soft 17–19 cells inside one table are partly noise.

**Exploration.** With ε = 0.2 every state-action pair was tried in all three runs (0 untried pairs); with ε = 0 the agent still saw all 280 states (random tie-breaking on the zero-initialised table and the random cards visit everything) but 17, 22 and 18 state-action pairs (seeds 11, 22, 33; sums ≥ 12) were never tried, i.e. some actions kept their initial 0 and were never evaluated. A zero estimate for an untried action is not evidence that it is good. Training reward shows the price of exploration: the ε = 0.2 curves stay around −0.12 to −0.15 because 20 % of actions are random, whereas ε = 0 training reaches about −0.06 in the last ten blocks. These training numbers are not comparable with the evaluation numbers, which use greedy play and frozen tables.

**Coverage.** The visit counts differ strongly between states (the median state has about 150–180 visits in 50 000 games, but the rarest have 12–19, and the fixed-policy runs had states with 1–3 visits after 10 000 games). Rarely visited states have noisy Q-values and sometimes a policy that differs between seeds.

**Variation across seeds.** The learned greedy tables agree across all three seeds in 212 of 280 states (ε = 0.2) and 221 of 280 (ε = 0). Disagreements concentrate in states with few visits and in states where hit and stick have almost the same value (fixed α = 0.1 keeps the Q-values moving). Evaluation of the frozen tables is much more stable than the tables themselves: the mean reward is between −0.058 and −0.072 for all six Q-learning runs.

**Did Q-learning improve on the baseline?** Yes, in all six runs (3 seeds × 2 values of ε): the fixed policy "hit below 20" has mean reward −0.350, −0.355, −0.355 (average −0.353; it busts a lot), the learned policies −0.058 to −0.072 (average −0.064 for ε = 0.2 and −0.066 for ε = 0); the improvement is +0.28 to +0.30 per run. This is far larger than the sampling noise of a 10 000-game evaluation (standard error ≈ 0.01). The difference between ε = 0.2 and ε = 0 (differences of ±0.01 between seeds, in different directions) is within that noise, so I cannot say which is better here; ε = 0 worked in this problem because the random cards and random tie-breaking supply the exploration, which would not be true in general. Finite training does not guarantee an improvement, and a policy mean of about −0.06 is still negative: Blackjack is a game with a house edge. I have no exact reference value for the optimal policy in this setting, so I cannot claim the learned policies are optimal.

**Cut-offs.** The 100-action safety limit was never reached (0 cut-offs in all training, evaluation and fixed-policy runs), so no games were excluded.
