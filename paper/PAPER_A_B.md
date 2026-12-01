# HW7 — paper work (Part A and Part B)

> This is the typed version of the paper solutions. The handwritten originals/scans must be
> saved next to this file (`paper/scans/`) and committed *before* the learning code — see SUBMISSION.md.
> `paper/paper_expected.csv` is this document's final numbers in machine-readable form;
> `paper_replay.py` compares the program with it (Part C).

## 0. The game in my own words

* **State** = what the player sees when it is their turn: `(player sum, dealer's showing card, usable ace?)`.
* **Actions**: `0 = stick` (stop; the dealer then draws until ≥ 17 and the game is scored), `1 = hit` (take one more card).
* **Reward**: `+1` win, `-1` loss, `0` draw, and `0` for every hit that does not bust. The only non-zero rewards come at the end.
* **Termination**: the game ends when the player sticks (after the dealer finishes) or when the player busts (sum > 21; reward −1 immediately). `END` is a marker with value 0, not a playable state.
* **Why the usable-ace flag is in the state.** A hand "17 with a usable ace" (soft 17) cannot bust on the next card (an ace counted 11 drops to 1), while "hard 17" busts on any card ≥ 5. The same sum therefore has different action values, different next-state distributions and a different future; without the flag the process is not Markov. In history C→D the total stays 17 but the flag changes 1→0 when a ten arrives.

---

## Part A — How many states and actions?

### A1. Blackjack

* Observation entries (sums 12–21, dealer 1–10, ace yes/no): **10 × 10 × 2 = 200**.
* Action labels: **2** (stick, hit). Q-table entries for this restricted table: **200 × 2 = 400**.
* The count does **not** include decision observations below 12 (4–11, no usable ace), nor `END`. It counts only a *part* of the observation space and is not the size of the environment's state space: the full game state also contains the dealer's hidden card and the actual cards (and Gymnasium's raw observation space is `Discrete(32)×Discrete(11)×Discrete(2) = 704` encodings, an upper bound that includes impossible ones; in my simulations the reachable decision observations were exactly 18×10 = 180 without ace (sums 4–21) + 10×10 = 100 with ace (12–21) = 280).
* Same observation, different situations: player 10+8 vs 9+9 (or 5+6+7) – all "18, no ace"; dealer showing 6 with hidden 10 (16) vs hidden 5 (11). The learner must not see the hidden card: a real player cannot, the policy would not be usable in the real game, and it would turn the task into a different (fully observed) problem.

### A2. Durak (2 players, 36 cards 6…A, non-transfer; elementary move = one card / pick up / end attack)

* Unordered six-card hands: **C(36,6) = 36·35·34·33·32·31 / 6! = 1 402 410 240 / 720 = 1 947 792**. A hand is a *set* (order of cards in hand is irrelevant), so a combination is used. A hand alone is **not** a game state: trump, stock, discard, cards on the table, phase and whose turn are also needed.
* I know my 6 cards + 1 exposed trump (7 known cards), so 29 cards are unseen; opponent's hand: **C(29,6) = 475 020** candidates. These are not all hidden states: the stock order matters for future draws. With the 23 remaining unseen stock cards (the exposed trump lies at the bottom of the stock) the consistent hidden configurations number 475 020 × 23! ≈ 1.2·10²⁸ — I only use this as an illustration of why counting hands is just a *component*; I do not claim a number of all reachable Durak states.
* Opening on an empty table with six distinct cards: **6** legal actions (cannot pick up or end the attack with nothing on the table).
* Concrete defense (trumps ♥, attack 10♣, hand 6♣ 9♣ A♣ 7♥ Q♥ 8♠): same suit & higher → **A♣** only (6♣, 9♣ are lower); trump against non-trump → **7♥, Q♥**; 8♠ is not allowed. Plus **pick up**. Legal actions: A♣, 7♥, Q♥, pick up = **4**.
* Full simulator state: both hands, stock (ordered), trump card/suit, discard pile, attack/defense pairs on the table, phase (attack / defend / extra attack / draw) and whose turn / who is attacker. The player observes: own hand, table, trump, discard pile, stock size, opponent's hand size (and cards known from pick-ups). The same visible table can hide different opponent hands and different stock orders, hence different future outcomes.

### A3. Tic-tac-toe

* Encodings: **3⁹ = 19 683** (upper bound). Not the number of legal positions because (1) counts must satisfy #X = #O or #X = #O+1 (e.g. nine X is encodable but illegal); (2) play stops at the first win, so boards with a finished win plus further moves/two winning lines are illegal. (Exact reachable count by enumeration: **5 478**, of which 958 are terminal.)
* Action labels: **9** (one per square). Position `X O X / . O . / . . .`: #X = 2, #O = 2 → **X to move**; empty squares = 5 → **5 legal placements** (O threatens the bottom middle square, but legality is not the same as good).
* Board contents *do* determine the turn in a legal game (#X = #O → X; #X = #O+1 → O; I verified by enumeration that no reachable board occurs with two different players to move). So multiplying every encoding by two does not count legal states – it double counts.

### A4. Small Nim (piles 2, 3, 4; take any positive number from one pile; last stone wins)

* Pile configurations: **(2+1)(3+1)(4+1) = 60**. With player to move: **60 × 2 = 120** encodings. This is an encoding count: from the start `(2,3,4)` with a given first player some encodings are unreachable (e.g. `(2,3,4)` with the second player to move; enumeration: 112 of 120 reachable) and the terminal `(0,0,0)` is not a decision position.
* Actions as (pile, number removed): at `(2,3,4)`: 2 + 3 + 4 = **9**; at `(0,1,2)`: 0 + 1 + 2 = **3**; at terminal `(0,0,0)`: **0**.
* "Choose a pile" alone is incomplete: the number of stones is part of the action. With unlabeled piles, positions are multisets: the 60 configurations collapse to **28** sorted triples, and symmetric moves (e.g. at `(2,2,3)` the two piles of 2) become the same action.

### Comparison table

| Game | Representation | State-count formula | Type of count | Action representation | Legal actions in the example | Hidden information |
| --- | --- | --- | --- | --- | --- | --- |
| Blackjack | (player sum 12–21, dealer card 1–10, usable ace) | 10 × 10 × 2 = 200 (Q: 400) | part of the observation space (restricted table) | 2 labels: stick, hit | 2 (hit, stick) at any decision | dealer's hole card (deck drawn with replacement) |
| Durak (2p, 36 cards) | own 6-card hand (component only) | C(36,6) = 1 947 792; opp. hands C(29,6) = 475 020 | component counts, not total states | elementary moves: one card / pick up / end attack | opening: 6; defense example: 4 | opponent's hand, stock order |
| Tic-tac-toe | 9 squares ∈ {empty, X, O} | 3⁹ = 19 683 | upper bound (exact reachable = 5 478) | 9 labels (squares) | 5 at `X O X/. O ./. . .` | none |
| Nim (2,3,4) | pile sizes + player to move | (3·4·5)·2 = 120 | encoding count (112 reachable) | (pile, number): 9 labels at start | 9 at (2,3,4); 3 at (0,1,2); 0 at terminal | none |

Largest Q-table: **Durak** by far (hands alone ≈ 2·10⁶, times table/stock/trump/turn, times several actions) – tabular Q-learning is hopeless there; tic-tac-toe is moderate (≤ 19 683 × 9 = 177 147 entries as an upper bound, ≈ 5 478 × ≤ 9 reachable); Blackjack (≈ 400–1 400) and Nim (≤ 120 × 9 = 1 080) are tiny. The number of action labels need not equal the number of legal actions now: a square already occupied, a pile that is empty or a card not in hand is a valid label but an illegal move; the legal-action set depends on the position (a legality mask is needed).

---

## Part B — Four methods by hand

Policy for the first three methods: hit below 20, stick at 20–21 → π(A)=π(C)=π(D)=hit, π(B)=π(E)=stick.
States: A=18, B=20, C=17 (usable ace), D=17, E=21, dealer 6. γ = 1, α = 0.1.

Games:  
G1: A –hit→ B (0); B –stick→ END (+1)  
G2: A –hit→ END (−1)  
G3: C –hit→ D (0); D –hit→ E (0); E –stick→ END (0)  
G4: A –hit→ B (0); B –stick→ END (−1)

### B1. Model-based learning

Counts: n(A,hit)=3 → B twice (G1,G4), END once (G2); n(B,stick)=2 → END twice; n(C,hit)=1 → D; n(D,hit)=1 → E; n(E,stick)=1 → END.

T̂(s'|s,a) = n(s,a,s') / n(s,a); R̂(s,a,s') = (sum of rewards on that triple) / n(s,a,s').

| (s, a, s') | n(s,a,s') | n(s,a) | T̂ | R̂ |
| --- | ---: | ---: | ---: | ---: |
| (A, hit, B) | 2 | 3 | 2/3 | 0 |
| (A, hit, END) | 1 | 3 | 1/3 | −1 |
| (B, stick, END) | 2 | 2 | 1 | (+1 + −1)/2 = 0 |
| (C, hit, D) | 1 | 1 | 1 | 0 |
| (D, hit, E) | 1 | 1 | 1 | 0 |
| (E, stick, END) | 1 | 1 | 1 | 0 |

Unobserved pairs: A-stick, B-hit, C-stick, D-stick, E-hit.

Synchronous policy evaluation, V₀ = 0, V_{k+1}(s) = Σ_{s'} T̂(s'|s,π(s)) [R̂ + V_k(s')] (V(END)=0):

* V₁(A) = 2/3·(0+V₀(B)) + 1/3·(−1+0) = −1/3; V₁(B) = 1·(0+0) = 0; V₁(C) = 0+V₀(D) = 0; V₁(D) = 0+V₀(E) = 0; V₁(E) = 0.
* V₂(A) = 2/3·(0+V₁(B)) + 1/3·(−1) = 2/3·0 − 1/3 = −1/3; V₂(B) = 0; V₂(C) = V₁(D) = 0; V₂(D) = V₁(E) = 0; V₂(E) = 0.

| | A | B | C | D | E |
| --- | ---: | ---: | ---: | ---: | ---: |
| V₁ | −1/3 | 0 | 0 | 0 | 0 |
| V₂ | −1/3 | 0 | 0 | 0 | 0 |

Why sample probabilities need not match the true ones: four hand-picked games are a tiny, non-random sample. From A (hard 18) the sample shows a bust in 1 of 3 hits (T̂ = 1/3), while the true chance that one card busts 18 is 10/13 ≈ 77 % (any card worth 4 or more). The statement of the task also says the histories are illustrative, not representative. Estimates exist only where data exist, and they are only as good as the sample.

### B2. Direct evaluation (every-visit Monte Carlo), γ = 1

Return from each nonterminal visit = sum of rewards until the end of that game.

| Game | Step | State | Return G |
| --- | ---: | --- | ---: |
| 1 | 1 | A | 0 + 1 = +1 |
| 1 | 2 | B | +1 |
| 2 | 1 | A | −1 |
| 3 | 1 | C | 0+0+0 = 0 |
| 3 | 2 | D | 0 |
| 3 | 3 | E | 0 |
| 4 | 1 | A | 0 + (−1) = −1 |
| 4 | 2 | B | −1 |

| State | Returns | Count | Average |
| --- | --- | ---: | ---: |
| A | +1, −1, −1 | 3 | −1/3 |
| B | +1, −1 | 2 | 0 |
| C | 0 | 1 | 0 |
| D | 0 | 1 | 0 |
| E | 0 | 1 | 0 |

### B3. TD(0): V(s) ← V(s) + α [ r + V(s') − V(s) ], α = 0.1, V₀ = 0, values kept across passes

| Pass | Game.step | Update | old V(s) | r | V(s') | target = r + V(s') | new V(s) = old + 0.1·(target − old) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.1 | A→B | 0 | 0 | 0 | 0 | 0 |
| 1 | 1.2 | B→END | 0 | +1 | 0 | 1 | 0 + 0.1·1 = 0.1 |
| 1 | 2.1 | A→END | 0 | −1 | 0 | −1 | −0.1 |
| 1 | 3.1 | C→D | 0 | 0 | 0 | 0 | 0 |
| 1 | 3.2 | D→E | 0 | 0 | 0 | 0 | 0 |
| 1 | 3.3 | E→END | 0 | 0 | 0 | 0 | 0 |
| 1 | 4.1 | A→B | −0.1 | 0 | 0.1 | 0.1 | −0.1 + 0.1·(0.1+0.1) = −0.08 |
| 1 | 4.2 | B→END | 0.1 | −1 | 0 | −1 | 0.1 + 0.1·(−1.1) = −0.01 |
| 2 | 1.1 | A→B | −0.08 | 0 | −0.01 | −0.01 | −0.08 + 0.1·0.07 = −0.073 |
| 2 | 1.2 | B→END | −0.01 | +1 | 0 | 1 | −0.01 + 0.1·1.01 = 0.091 |
| 2 | 2.1 | A→END | −0.073 | −1 | 0 | −1 | −0.073 + 0.1·(−0.927) = −0.1657 |
| 2 | 3.1 | C→D | 0 | 0 | 0 | 0 | 0 |
| 2 | 3.2 | D→E | 0 | 0 | 0 | 0 | 0 |
| 2 | 3.3 | E→END | 0 | 0 | 0 | 0 | 0 |
| 2 | 4.1 | A→B | −0.1657 | 0 | 0.091 | 0.091 | −0.1657 + 0.1·0.2567 = −0.14003 |
| 2 | 4.2 | B→END | 0.091 | −1 | 0 | −1 | 0.091 + 0.1·(−1.091) = −0.0181 |

| | A | B | C | D | E |
| --- | ---: | ---: | ---: | ---: | ---: |
| after pass 1 | −0.08 | −0.01 | 0 | 0 | 0 |
| after pass 2 | −0.14003 | −0.0181 | 0 | 0 | 0 |

### B4. Q-learning: Q(s,a) ← Q(s,a) + α [ r + max_{a'} Q(s',a') − Q(s,a) ]; fresh zero table; max over both hit and stick (unobserved = 0)

| Pass | Game.step | Update | old Q | r | max Q(s',·) | target | new Q |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.1 | Q(A,hit) | 0 | 0 | 0 | 0 | 0 |
| 1 | 1.2 | Q(B,stick) | 0 | +1 | 0 (END) | 1 | 0.1 |
| 1 | 2.1 | Q(A,hit) | 0 | −1 | 0 (END) | −1 | −0.1 |
| 1 | 3.1 | Q(C,hit) | 0 | 0 | 0 | 0 | 0 |
| 1 | 3.2 | Q(D,hit) | 0 | 0 | 0 | 0 | 0 |
| 1 | 3.3 | Q(E,stick) | 0 | 0 | 0 (END) | 0 | 0 |
| 1 | 4.1 | Q(A,hit) | −0.1 | 0 | max(Q(B,hit)=0, Q(B,stick)=0.1) = 0.1 | 0.1 | −0.1 + 0.1·0.2 = −0.08 |
| 1 | 4.2 | Q(B,stick) | 0.1 | −1 | 0 (END) | −1 | 0.1 + 0.1·(−1.1) = −0.01 |
| 2 | 1.1 | Q(A,hit) | −0.08 | 0 | max(Q(B,hit)=0, Q(B,stick)=−0.01) = **0** | 0 | −0.08 + 0.1·0.08 = −0.072 |
| 2 | 1.2 | Q(B,stick) | −0.01 | +1 | 0 | 1 | −0.01 + 0.1·1.01 = 0.091 |
| 2 | 2.1 | Q(A,hit) | −0.072 | −1 | 0 | −1 | −0.072 + 0.1·(−0.928) = −0.1648 |
| 2 | 3.1–3.3 | Q(C,hit), Q(D,hit), Q(E,stick) | 0 | 0 | 0 | 0 | 0 |
| 2 | 4.1 | Q(A,hit) | −0.1648 | 0 | max(0, 0.091) = 0.091 | 0.091 | −0.1648 + 0.1·0.2558 = −0.13922 |
| 2 | 4.2 | Q(B,stick) | 0.091 | −1 | 0 | −1 | 0.091 + 0.1·(−1.091) = −0.0181 |

Final Q-values (stick / hit): A: 0 / −0.13922; B: −0.0181 / 0; C: 0 / 0; D: 0 / 0; E: 0 / 0.  
Greedy: A → **stick** (0 > −0.139, but stick was never tried!), B → **hit** (0 > −0.0181, hit never tried), C, D, E → **ties** (0 = 0).

Why does an untried action's zero not mean "good"? Zero is only the initial value; it comes from no experience. Here it makes an untried action look better than a tried action with a slightly negative estimate, and it also enters the max in the targets (Q(A,hit) pass 2 step 1.1 used max(0, −0.01) = 0). Exploration is needed to replace such zeros with data.

### Why the four final tables differ

They use different data in different ways: model-based pools successors (V(A) = −1/3 uses the *average* of all three A outcomes and the model of B), Monte Carlo averages whole-game returns (A: −1/3, B: 0), TD/Q do small steps with α = 0.1 from zero so after 8 updates they are still biased towards 0 and depend on update order (A: −0.14, B: −0.018), and Q-learning's max over unobserved actions makes it differ from TD in pass 2 (Q(A,hit) = −0.13922 vs V(A) = −0.14003). Four games are far too few for convergence. The prescribed replay checks the update formulas only; it does not test action selection or exploration.
