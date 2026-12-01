"""The four learning methods, written from scratch (no RL library).

States are hashable (labels such as "A", or tuples (sum, dealer, ace)).
END is the terminal marker: it is never a playable state and its value is 0.
Actions: 0 = stick, 1 = hit.
"""
from collections import defaultdict
import numpy as np

END = "END"
STICK, HIT = 0, 1
ACTIONS = (STICK, HIT)
ACTION_NAME = {STICK: "stick", HIT: "hit"}


# --------------------------------------------------------------------------
# 1. Model-based learning (count -> estimate T, R -> evaluate the policy)
# --------------------------------------------------------------------------
class ModelBased:
    def __init__(self, gamma=1.0):
        self.gamma = gamma
        self.count = defaultdict(int)         # (s, a, s') -> n
        self.total = defaultdict(int)         # (s, a)     -> n
        self.reward_sum = defaultdict(float)  # (s, a, s') -> sum of rewards

    def observe(self, s, a, r, s2):
        self.count[(s, a, s2)] += 1
        self.total[(s, a)] += 1
        self.reward_sum[(s, a, s2)] += r

    def T(self, s, a, s2):
        return self.count[(s, a, s2)] / self.total[(s, a)]

    def R(self, s, a, s2):
        return self.reward_sum[(s, a, s2)] / self.count[(s, a, s2)]

    def model_rows(self):
        rows = []
        for (s, a, s2), n in self.count.items():
            rows.append((s, a, s2, n, self.total[(s, a)], n / self.total[(s, a)],
                         self.reward_sum[(s, a, s2)] / n))
        return rows

    def _outcomes(self):
        out = defaultdict(list)
        for (s, a, s2) in self.count:
            out[(s, a)].append(s2)
        return out

    def evaluate(self, policy, sweeps=None, tol=1e-6, max_sweeps=10000):
        """Synchronous policy evaluation on the learned model, V0 = 0.

        sweeps=k  -> exactly k sweeps, returns list [V1..Vk].
        sweeps=None -> iterate until max |change| < tol or max_sweeps.
        Returns dict(V, missing, affected, sweeps, converged, delta, history).
        States whose policy action was never observed are `missing`; a value
        that depends (directly or not) on a missing successor is `affected`.
        """
        outcomes = self._outcomes()
        states = sorted({s for (s, _a) in self.total}, key=str)
        missing = {s for s in states if (s, policy(s)) not in self.total}
        V = {s: 0.0 for s in states}
        history = []
        delta, k, converged = float("inf"), 0, False
        while True:
            if sweeps is not None and k >= sweeps:
                break
            if sweeps is None and k >= max_sweeps:
                break
            newV, delta = {}, 0.0
            for s in states:
                if s in missing:
                    newV[s] = 0.0
                    continue
                a = policy(s)
                v = 0.0
                for s2 in outcomes[(s, a)]:
                    nxt = 0.0 if s2 == END else V.get(s2, 0.0)
                    v += self.T(s, a, s2) * (self.R(s, a, s2) + self.gamma * nxt)
                newV[s] = v
                delta = max(delta, abs(v - V[s]))
            V = newV
            k += 1
            history.append(dict(V))
            if sweeps is None and delta < tol:
                converged = True
                break
        affected = set()
        changed = True
        while changed:
            changed = False
            for s in states:
                if s in missing or s in affected:
                    continue
                for s2 in outcomes[(s, policy(s))]:
                    if s2 != END and (s2 in missing or s2 in affected or s2 not in V):
                        affected.add(s); changed = True; break
        return dict(V=V, missing=missing, affected=affected, sweeps=k,
                    converged=converged if sweeps is None else None,
                    delta=delta, history=history)


# --------------------------------------------------------------------------
# 2. Direct evaluation: every-visit Monte Carlo
# --------------------------------------------------------------------------
class MonteCarlo:
    def __init__(self, gamma=1.0):
        self.gamma = gamma
        self.sum = defaultdict(float)
        self.n = defaultdict(int)

    def process_episode(self, episode):
        """episode = [(s, a, r, s2), ...] ending in END.  Returns the list
        [(s, return)] in time order (useful for printing)."""
        G, returns = 0.0, []
        for (s, a, r, s2) in reversed(episode):
            G = r + self.gamma * G
            returns.append((s, G))
        returns.reverse()
        for s, G in returns:
            self.sum[s] += G
            self.n[s] += 1
        return returns

    def value(self, s):
        return self.sum[s] / self.n[s] if self.n[s] else None


# --------------------------------------------------------------------------
# 3. TD(0)
# --------------------------------------------------------------------------
class TD0:
    def __init__(self, alpha=0.1, gamma=1.0):
        self.alpha, self.gamma = alpha, gamma
        self.V = defaultdict(float)
        self.n = defaultdict(int)  # number of updates of V(s)

    def update(self, s, r, s2):
        old = self.V[s]
        succ = 0.0 if s2 == END else self.V[s2]
        target = r + self.gamma * succ
        new = old + self.alpha * (target - old)
        self.V[s] = new
        self.n[s] += 1
        return old, succ, target, new


# --------------------------------------------------------------------------
# 4. Q-learning (off-policy TD control)
# --------------------------------------------------------------------------
class QLearning:
    def __init__(self, alpha=0.1, gamma=1.0):
        self.alpha, self.gamma = alpha, gamma
        self.Q = defaultdict(float)
        self.N = defaultdict(int)

    def max_q(self, s):
        return 0.0 if s == END else max(self.Q[(s, a)] for a in ACTIONS)

    def update(self, s, a, r, s2):
        old = self.Q[(s, a)]
        succ = self.max_q(s2)
        target = r + self.gamma * succ
        new = old + self.alpha * (target - old)
        self.Q[(s, a)] = new
        self.N[(s, a)] += 1
        return old, succ, target, new

    def greedy(self, s, rng):
        q0, q1 = self.Q[(s, STICK)], self.Q[(s, HIT)]
        if q0 == q1:
            return int(rng.integers(2))      # random tie-break (seeded generator)
        return HIT if q1 > q0 else STICK

    def choose(self, s, eps, rng):
        # eps = 0 removes the exploration branch entirely (no random draw for it)
        if eps > 0 and rng.random() < eps:
            return int(rng.integers(2))      # uniform over the two actions
        return self.greedy(s, rng)
