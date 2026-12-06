# Completed closed-loop planning

| Arm | DF any /54 | LeWM any /54 | DF final /54 | LeWM final /54 | DF distance (px) | LeWM distance (px) |
| --- | --- | --- | --- | --- | --- | --- |
| A (Gaussian) | 9 | 6 | 0 | 2 | 106.45 | 224.15 |
| B (Laplace) | 7 | 5 | 0 | 0 | 124.20 | 220.27 |
| C (VICReg) | 10 | 3 | 2 | 0 | 144.77 | 201.09 |
| D (Elliptical Laplace) | 9 | 0 | 0 | 0 | 117.53 | 252.82 |
| E (Exponent 0.5) | 8 | 2 | 1 | 0 | 128.47 | 214.85 |
| G (Uniform) | 8 | 4 | 0 | 0 | 109.76 | 238.39 |

DF uses guided diffusion; LeWM uses CEM. Both execute 50 actions with ten replans. D failed its encoder moment gate. Experiment arm G is report arm F.

# One-block fixed-candidate selection

| Arm | True-feature reference /54 | DF eight-draw /54 | LeWM /54 |
| --- | --- | --- | --- |
| A | 47 | 7 | 33 |
| B | 48 | 12 | 31 |
| C | 31 | 5 | 11 |
| D | 36 | 5 | 11 |
| E | 46 | 3 | 22 |
| G | 43 | 4 | 25 |

Selection chooses among 63 recorded distractors. It is distinct from closed-loop planning. See the CSV files for every horizon and docs/metrics.md for definitions.
