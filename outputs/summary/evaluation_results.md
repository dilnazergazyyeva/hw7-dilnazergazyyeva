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
