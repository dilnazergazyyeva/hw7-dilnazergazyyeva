"""If gymnasium is installed, check that LocalBlackjack reproduces it exactly."""
import sys
from blackjack_env import LocalBlackjack, make_env

env, desc = make_env(True)
if isinstance(env, LocalBlackjack):
    print("gymnasium is not installed - nothing to compare.  pip install gymnasium")
    sys.exit(0)
loc = LocalBlackjack()
bad = 0
for seed in (11, 22, 33):
    o1, _ = env.reset(seed=seed); o2, _ = loc.reset(seed=seed)
    for g in range(2000):
        if g: o1, _ = env.reset(); o2, _ = loc.reset()
        assert tuple(o1) == tuple(o2), (seed, g, o1, o2)
        done = False
        while not done:
            a = 1 if o1[0] < 17 else 0
            o1, r1, t1, _, _ = env.step(a); o2, r2, t2, _, _ = loc.step(a)
            if (tuple(o1), r1, t1) != (tuple(o2), r2, t2):
                bad += 1; print("MISMATCH", seed, g, o1, o2, r1, r2)
            done = t1
print("compared with", desc, "-> mismatches:", bad)
sys.exit(1 if bad else 0)
