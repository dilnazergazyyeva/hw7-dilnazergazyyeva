"""Environment access for HW7.

make_env() returns Gymnasium's Blackjack-v1 (natural=False, sab=False) when the
`gymnasium` package is installed.  If it is not installed (e.g. an offline
machine), it falls back to LocalBlackjack, a re-implementation of the same
rules that consumes the random generator in the same order as Gymnasium's
implementation.  `check_env_clone.py` compares both when gymnasium is present.

Observation: (player sum, dealer showing card, usable ace 0/1).
Actions: 0 = stick, 1 = hit.  Rewards: +1 win, -1 loss, 0 draw.
"""
import numpy as np

DECK = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10]


def _draw_card(rng):
    return int(rng.choice(DECK))


def _draw_hand(rng):
    return [_draw_card(rng), _draw_card(rng)]


def _usable_ace(hand):
    return 1 in hand and sum(hand) + 10 <= 21


def _sum_hand(hand):
    return sum(hand) + 10 if _usable_ace(hand) else sum(hand)


def _is_bust(hand):
    return _sum_hand(hand) > 21


def _score(hand):
    return 0 if _is_bust(hand) else _sum_hand(hand)


def _cmp(a, b):
    return float(a > b) - float(a < b)


class LocalBlackjack:
    """Blackjack-v1 with natural=False, sab=False (same rules / same RNG use)."""

    def __init__(self):
        self.np_random = np.random.Generator(np.random.PCG64(np.random.SeedSequence()))

    def _obs(self):
        return (_sum_hand(self.player), self.dealer[0], int(_usable_ace(self.player)))

    def step(self, action):
        if action:  # hit
            self.player.append(_draw_card(self.np_random))
            if _is_bust(self.player):
                return self._obs(), -1.0, True, False, {}
            return self._obs(), 0.0, False, False, {}
        # stick: dealer draws to at least 17
        while _sum_hand(self.dealer) < 17:
            self.dealer.append(_draw_card(self.np_random))
        reward = _cmp(_score(self.player), _score(self.dealer))
        return self._obs(), reward, True, False, {}

    def reset(self, seed=None):
        if seed is not None:
            self.np_random = np.random.Generator(
                np.random.PCG64(np.random.SeedSequence(seed)))
        self.dealer = _draw_hand(self.np_random)
        self.player = _draw_hand(self.np_random)
        # Gymnasium also draws a card suit / face for rendering at reset;
        # reproduced here so that the random stream stays identical.
        dealer_card_value = self.dealer[0]
        self.np_random.choice(["C", "D", "H", "S"])
        if dealer_card_value == 10:
            self.np_random.choice(["J", "Q", "K"])
        return self._obs(), {}


def make_env(prefer_gymnasium=True):
    """Return (env, description_string)."""
    if prefer_gymnasium:
        try:
            import gymnasium as gym
            env = gym.make("Blackjack-v1", natural=False, sab=False)
            return env, f"gymnasium {gym.__version__} Blackjack-v1 (natural=False, sab=False)"
        except Exception:
            pass
    return LocalBlackjack(), "LocalBlackjack (re-implementation of Gymnasium Blackjack-v1; gymnasium not installed)"
