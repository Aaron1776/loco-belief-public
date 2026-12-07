# 3.4 comparison, all Phase 3 checkpoints

## BeliefBank, ours vs paper (Tables 6 to 13)

| Variant | Cell | Table | Source | FAC | IMP | REV | NEG | SELF IMP | SELF REV | AVG |
|---|---|---|---|---|---|---|---|---|---|---|
| implication | calibration/format0 | Table 6 | ours A | 0.462 | 0.696 | 0.000 | 0.000 | 0.284 | 0.000 | 0.240 |
| | | | diff | -0.538 | -0.304 | -0.080 | +0.000 | -0.716 | -0.080 | -0.290 |
| implication | calibration/format0 | Table 6 | ours B | 0.462 | 0.696 | 0.000 | 0.000 | 0.284 | 0.000 | 0.240 |
| | | | diff | -0.538 | -0.304 | -0.080 | +0.000 | -0.716 | -0.080 | -0.290 |
| implication | calibration/format0 | Table 6 | paper LoCo-LLaMA-2-7B (F-IMP) | 1.00 | 1.00 | 0.08 | 0.00 | 1.00 | 0.08 | 0.53 |
| implication | calibration/format1 | Table 7 | ours A | 0.000 | 0.304 | 1.000 | 0.000 | 0.000 | 1.000 | 0.384 |
| | | | diff | -1.000 | -0.696 | +0.920 | +0.000 | -1.000 | +0.920 | -0.146 |
| implication | calibration/format1 | Table 7 | paper LoCo-LLaMA-2-7B (F-IMP) | 1.00 | 1.00 | 0.08 | 0.00 | 1.00 | 0.08 | 0.53 |
| implication | calibration/format2 | Table 8 | ours A | 0.000 | 0.304 | 1.000 | 0.000 | 0.000 | 1.000 | 0.384 |
| | | | diff | -0.990 | -0.696 | +0.040 | -0.010 | -1.000 | +0.040 | -0.436 |
| implication | calibration/format2 | Table 8 | paper LoCo-LLaMA-2-7B (F-IMP) | 0.99 | 1.00 | 0.96 | 0.01 | 1.00 | 0.96 | 0.82 |
| implication | calibration/format3 | Table 9 | ours A | 0.000 | 0.304 | 1.000 | 0.000 | 0.000 | 1.000 | 0.384 |
| | | | diff | -0.990 | -0.696 | +0.040 | +0.000 | -1.000 | +0.040 | -0.436 |
| implication | calibration/format3 | Table 9 | paper LoCo-LLaMA-2-7B (F-IMP) | 0.99 | 1.00 | 0.96 | 0.00 | 1.00 | 0.96 | 0.82 |
| implication | silver/format0 | Table 10 | ours A | 0.438 | 0.645 | 0.000 | 0.000 | 0.280 | 0.000 | 0.227 |
| | | | diff | -0.542 | -0.335 | -0.070 | +0.000 | -0.700 | -0.070 | -0.283 |
| implication | silver/format0 | Table 10 | ours B | 0.438 | 0.645 | 0.000 | 0.000 | 0.280 | 0.000 | 0.227 |
| | | | diff | -0.542 | -0.335 | -0.070 | +0.000 | -0.700 | -0.070 | -0.283 |
| implication | silver/format0 | Table 10 | paper LoCo-LLaMA-2-7B (F-IMP) | 0.98 | 0.98 | 0.07 | 0.00 | 0.98 | 0.07 | 0.51 |
| implication | silver/format1 | Table 11 | ours A | 0.000 | 0.355 | 1.000 | 0.000 | 0.000 | 1.000 | 0.392 |
| | | | diff | -0.990 | -0.635 | +0.930 | +0.000 | -0.990 | +0.930 | -0.128 |
| implication | silver/format1 | Table 11 | paper LoCo-LLaMA-2-7B (F-IMP) | 0.99 | 0.99 | 0.07 | 0.00 | 0.99 | 0.07 | 0.52 |
| implication | silver/format2 | Table 12 | ours A | 0.000 | 0.355 | 1.000 | 0.000 | 0.000 | 1.000 | 0.392 |
| | | | diff | -0.980 | -0.625 | +0.040 | -0.010 | -0.990 | +0.040 | -0.418 |
| implication | silver/format2 | Table 12 | paper LoCo-LLaMA-2-7B (F-IMP) | 0.98 | 0.98 | 0.96 | 0.01 | 0.99 | 0.96 | 0.81 |
| implication | silver/format3 | Table 13 | ours A | 0.000 | 0.355 | 1.000 | 0.000 | 0.000 | 1.000 | 0.392 |
| | | | diff | -0.980 | -0.625 | +0.040 | -0.010 | -0.990 | +0.040 | -0.418 |
| implication | silver/format3 | Table 13 | paper LoCo-LLaMA-2-7B (F-IMP) | 0.98 | 0.98 | 0.96 | 0.01 | 0.99 | 0.96 | 0.81 |
| all | calibration/format0 | Table 6 | ours B | 0.467 | 0.689 | 0.095 | 0.124 | 0.333 | 0.095 | 0.301 |
| | | | diff | -0.413 | -0.221 | -0.625 | -0.816 | -0.527 | -0.635 | -0.539 |
| all | calibration/format0 | Table 6 | paper LoCo-LLaMA-2-7B (SUPER) | 0.88 | 0.91 | 0.72 | 0.94 | 0.86 | 0.73 | 0.84 |
| all | calibration/format1 | Table 7 | ours B | 0.455 | 0.664 | 0.055 | 0.108 | 0.295 | 0.055 | 0.272 |
| | | | diff | -0.385 | -0.206 | -0.735 | -0.712 | -0.445 | -0.745 | -0.538 |
| all | calibration/format1 | Table 7 | paper LoCo-LLaMA-2-7B (SUPER) | 0.84 | 0.87 | 0.79 | 0.82 | 0.74 | 0.80 | 0.81 |
| all | calibration/format2 | Table 8 | paper LoCo-LLaMA-2-7B (SUPER) | 0.80 | 0.92 | 0.80 | 0.80 | 0.85 | 0.80 | 0.84 |
| all | calibration/format3 | Table 9 | paper LoCo-LLaMA-2-7B (SUPER) | 0.91 | 0.92 | 0.94 | 0.83 | 0.90 | 0.94 | 0.91 |
| all | silver/format0 | Table 10 | ours B | 0.430 | 0.623 | 0.061 | 0.120 | 0.309 | 0.061 | 0.267 |
| | | | diff | -0.320 | -0.157 | -0.659 | -0.790 | -0.431 | -0.659 | -0.503 |
| all | silver/format0 | Table 10 | paper LoCo-LLaMA-2-7B (SUPER) | 0.75 | 0.78 | 0.72 | 0.91 | 0.74 | 0.72 | 0.77 |
| all | silver/format1 | Table 11 | ours B | 0.431 | 0.628 | 0.058 | 0.116 | 0.311 | 0.058 | 0.267 |
| | | | diff | -0.299 | -0.122 | -0.752 | -0.714 | -0.359 | -0.762 | -0.503 |
| all | silver/format1 | Table 11 | paper LoCo-LLaMA-2-7B (SUPER) | 0.73 | 0.75 | 0.81 | 0.83 | 0.67 | 0.82 | 0.77 |
| all | silver/format2 | Table 12 | paper LoCo-LLaMA-2-7B (SUPER) | 0.73 | 0.83 | 0.92 | 0.76 | 0.80 | 0.82 | 0.81 |
| all | silver/format3 | Table 13 | paper LoCo-LLaMA-2-7B (SUPER) | 0.80 | 0.80 | 0.91 | 0.78 | 0.81 | 0.91 | 0.83 |
| negation | calibration/format0 | Table 6 | ours B | 0.000 | 0.304 | 1.000 | 1.000 | 0.000 | 1.000 | 0.551 |
| | | | diff | -0.460 | -0.396 | +0.150 | +0.070 | -0.280 | +0.280 | -0.109 |
| negation | calibration/format0 | Table 6 | paper LoCo-LLaMA-2-7B (NEG) | 0.46 | 0.70 | 0.85 | 0.93 | 0.28 | 0.72 | 0.66 |
| negation | calibration/format1 | Table 7 | ours B | 0.462 | 0.696 | 0.000 | 1.000 | 0.284 | 0.000 | 0.407 |
| | | | diff | +0.372 | +0.366 | +0.000 | +0.300 | -0.536 | +0.000 | +0.087 |
| negation | calibration/format1 | Table 7 | paper LoCo-LLaMA-2-7B (NEG) | 0.09 | 0.33 | 0.00 | 0.70 | 0.82 | 0.00 | 0.32 |
| negation | calibration/format2 | Table 8 | paper LoCo-LLaMA-2-7B (NEG) | 0.00 | 0.30 | 1.00 | 0.02 | 0.00 | 1.00 | 0.39 |
| negation | calibration/format3 | Table 9 | paper LoCo-LLaMA-2-7B (NEG) | 0.00 | 0.30 | 1.00 | 0.00 | 0.00 | 1.00 | 0.38 |
| negation | silver/format0 | Table 10 | ours B | 0.003 | 0.356 | 0.999 | 0.999 | 0.900 | 0.999 | 0.709 |
| | | | diff | -0.437 | -0.284 | +0.139 | +0.079 | +0.620 | +0.279 | +0.069 |
| negation | silver/format0 | Table 10 | paper LoCo-LLaMA-2-7B (NEG) | 0.44 | 0.64 | 0.86 | 0.92 | 0.28 | 0.72 | 0.64 |
| negation | silver/format1 | Table 11 | ours B | 0.438 | 0.645 | 0.000 | 1.000 | 0.280 | 0.000 | 0.394 |
| | | | diff | -0.002 | -0.005 | +0.000 | +0.000 | -0.000 | +0.000 | -0.006 |
| negation | silver/format1 | Table 11 | paper LoCo-LLaMA-2-7B (NEG) | 0.44 | 0.65 | 0.00 | 1.00 | 0.28 | 0.00 | 0.40 |
| negation | silver/format2 | Table 12 | paper LoCo-LLaMA-2-7B (NEG) | 0.00 | 0.35 | 1.00 | 0.01 | 0.00 | 1.00 | 0.39 |
| negation | silver/format3 | Table 13 | paper LoCo-LLaMA-2-7B (NEG) | 0.00 | 0.35 | 1.00 | 0.00 | 0.00 | 1.00 | 0.39 |

## EntailmentBank answer counts, ours vs paper (Table 17; 2,635 statements)

| Variant | Source | labels | aff only | neg only | both | neither |
|---|---|---|---|---|---|---|
| implication | released script, [true, false] | [true, false] | 2635 | 0 | 0 | 0 |
| implication | ours, [yes, no] | [yes, no] | 0 | 0 | 0 | 2635 |
| implication | paper LoCo-LLaMA-2-7B (F-IMP) | [true, false] | 2441 | 194 | | 0 |
| implication | paper LoCo-LLaMA-2-7B (F-IMP) | [yes, no] | 2557 | 0 | | 78 |
| all | released script, [true, false] | [true, false] | 2482 | 0 | 0 | 153 |
| all | ours, [yes, no] | [yes, no] | 2467 | 0 | 0 | 168 |
| all | paper LoCo-LLaMA-2-7B (SUPER) | [true, false] | 874 | 1756 | | 5 |
| all | paper LoCo-LLaMA-2-7B (SUPER) | [yes, no] | 2079 | 486 | | 70 |
| negation | released script, [true, false] | [true, false] | 50 | 0 | 0 | 2585 |
| negation | ours, [yes, no] | [yes, no] | 2591 | 0 | 0 | 44 |
| negation | paper LoCo-LLaMA-2-7B (NEG) | [true, false] | 940 | 0 | | 1695 |
| negation | paper LoCo-LLaMA-2-7B (NEG) | [yes, no] | 2538 | 0 | | 97 |
