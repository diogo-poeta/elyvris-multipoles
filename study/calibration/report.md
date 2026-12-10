# Anapole indicator calibration on Mie spheres (D7)

Run: 627 spheres, 209 of them held out for this report (seed 7); 3175 Cp dips; 774 minima of the exact ED scattering.
Worst quadrature error (exact Cp against Mie, relative to the peak): 2.4e-09.
Definitions: tools/calibrate_indicator.py. "Right" = share of reports that are true anapoles (truth depth 10x); "found" = share of true anapoles reported.

## The signs at true anapoles and at other Cp dips (test spheres, exact field, 5 nm)

160 dips at a true anapole, 67 other dips. Percentiles 5 / 50 / 95.

| sign | true anapoles | other dips |
|---|---|---|
| A depth (Cp dip / peaks) | 7.77e-06 / 0.00581 / 0.0831 | 0.126 / 0.418 / 0.995 |
| B1 ratio | 0.00426 / 0.0848 / 0.462 | 0.1 / 0.555 / 0.774 |
| B2 abs(phase) (rad) | 5.1e-17 / 0.0588 / 2.31 | 4.08e-12 / 0.28 / 2.27 |
| D split delta | 0.067 / 0.22 / 11 | 0.0337 / 0.379 / 4.99 |

## Limits before D7: {"depth": 3.0, "ratio": 0.5, "phase": 0.5, "split": 0.2}

| input | step (nm) | strong: reports / right / found | probable or better: reports / right / found |
|---|---|---|---|
| exact field | 2 | 88 | 0.818 | 0.450 | 184 | 0.864 | 0.994 |
| exact field | 5 | 87 | 0.828 | 0.450 | 182 | 0.863 | 0.981 |
| exact field | 10 | 86 | 0.837 | 0.450 | 179 | 0.860 | 0.963 |
| exact field | 15 | 77 | 0.818 | 0.394 | 176 | 0.875 | 0.963 |
| grid r/20 (28 true) | 5 | 15 | 0.867 | 0.464 | 34 | 0.824 | 1.000 |

## Limits adopted (D7): {"depth": 10.0, "ratio": 0.5, "phase": 0.5, "split": 0.2}

| input | step (nm) | strong: reports / right / found | probable or better: reports / right / found |
|---|---|---|---|
| exact field | 2 | 72 | 1.000 | 0.450 | 158 | 1.000 | 0.988 |
| exact field | 5 | 72 | 1.000 | 0.450 | 157 | 1.000 | 0.981 |
| exact field | 10 | 72 | 1.000 | 0.450 | 150 | 1.000 | 0.938 |
| exact field | 15 | 62 | 1.000 | 0.388 | 148 | 1.000 | 0.925 |
| grid r/20 (28 true) | 5 | 13 | 1.000 | 0.464 | 27 | 1.000 | 0.964 |

## "Strong" by size parameter k r (adopted limits, exact field, 5 nm)

| k r | true anapoles | strong found |
|---|---|---|
| 0-1.5 | 23 | 0.96 |
| 1.5-2 | 38 | 0.89 |
| 2-3 | 37 | 0.00 |
| 3-9 | 62 | 0.26 |

## Adopted limits against other truth depths (exact field, 5 nm)

| truth depth | strong: right / found | probable or better: right / found |
|---|---|---|
| 5x | 1.000 / 0.407 | 1.000 / 0.887 |
| 10x | 1.000 / 0.450 | 1.000 / 0.981 |
| 20x | 0.819 / 0.450 | 0.834 / 1.000 |
