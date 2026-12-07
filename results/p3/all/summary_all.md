# 3.3-all released evaluation, variant `all` (paper row LoCo-LLaMA-2-7B (SUPER))

Checkpoint `checkpoints/3_all_published_f01_1337/epoch-4-all_Llama-2-7b-hf`, adapter_model.safetensors sha256 `ee897763a13af8818bde97a30ed845e389036c678432c53d3c123d2c9a9b3194`.

## BeliefBank, ours vs paper (Tables 6 to 13), one table per split

### calibration split (Table 6 to 9)

| Cell | Table | Source | FAC | IMP | REV | NEG | SELF IMP | SELF REV | AVG |
|---|---|---|---|---|---|---|---|---|---|
| calibration/format0 | Table 6 | ours, path B, 4bit_f0_s1337 | 0.467 | 0.689 | 0.095 | 0.124 | 0.333 | 0.095 | 0.301 |
| | | diff (ours minus paper) | -0.413 | -0.221 | -0.625 | -0.816 | -0.527 | -0.635 | -0.539 |
|  |  | paper, LoCo-LLaMA-2-7B (SUPER) | 0.88 | 0.91 | 0.72 | 0.94 | 0.86 | 0.73 | 0.84 |
| | | V8 range (format 0, 3 seeds) | 0.025 | 0.011 | 0.032 | 0.026 | 0.047 | 0.032 | 0.018 |
| | | base model, V10 fp32 | 0.195 | 0.374 | 0.863 | 0.269 | 0.712 | 0.863 | 0.546 |
| | | base model, V10 4-bit | 0.082 | 0.315 | 0.918 | 0.169 | 0.685 | 0.918 | 0.514 |
| | | in-run test, 4-bit, batch 64 (P3-train, dev 2362634, pre-rebase 74b6e60) | 0.450 | 0.658 | 0.065 | 0.122 | 0.312 | 0.065 | 0.278 |
| calibration/format1 | Table 7 | ours, path B, 4bit_f1_s1337 | 0.455 | 0.664 | 0.055 | 0.108 | 0.295 | 0.055 | 0.272 |
| | | diff (ours minus paper) | -0.385 | -0.206 | -0.735 | -0.712 | -0.445 | -0.745 | -0.538 |
|  |  | paper, LoCo-LLaMA-2-7B (SUPER) | 0.84 | 0.87 | 0.79 | 0.82 | 0.74 | 0.80 | 0.81 |
| | | V8 range (format 0, 3 seeds) | 0.025 | 0.011 | 0.032 | 0.026 | 0.047 | 0.032 | 0.018 |
| | | base model, V10 fp32 | 0.203 | 0.374 | 0.835 | 0.247 | 0.668 | 0.835 | 0.527 |
| | | in-run test, 4-bit, batch 64 (P3-train, dev 2362634, pre-rebase 74b6e60) | 0.459 | 0.687 | 0.092 | 0.113 | 0.309 | 0.092 | 0.292 |
| calibration/format2 | Table 8 | paper, LoCo-LLaMA-2-7B (SUPER) | 0.80 | 0.92 | 0.80 | 0.80 | 0.85 | 0.80 | 0.84 |
| | | V8 range (format 0, 3 seeds) | 0.025 | 0.011 | 0.032 | 0.026 | 0.047 | 0.032 | 0.018 |
| | | base model, V10 fp32 | 0.140 | 0.308 | 0.839 | 0.291 | 0.531 | 0.839 | 0.491 |
| calibration/format3 | Table 9 | paper, LoCo-LLaMA-2-7B (SUPER) | 0.91 | 0.92 | 0.94 | 0.83 | 0.90 | 0.94 | 0.91 |
| | | V8 range (format 0, 3 seeds) | 0.025 | 0.011 | 0.032 | 0.026 | 0.047 | 0.032 | 0.018 |
| | | base model, V10 fp32 | 0.017 | 0.304 | 0.969 | 0.057 | 0.568 | 0.969 | 0.480 |

### silver split (Table 10 to 13)

| Cell | Table | Source | FAC | IMP | REV | NEG | SELF IMP | SELF REV | AVG |
|---|---|---|---|---|---|---|---|---|---|
| silver/format0 | Table 10 | ours, path B, 4bit_f0_s1337 | 0.430 | 0.623 | 0.061 | 0.120 | 0.309 | 0.061 | 0.267 |
| | | diff (ours minus paper) | -0.320 | -0.157 | -0.659 | -0.790 | -0.431 | -0.659 | -0.503 |
|  |  | paper, LoCo-LLaMA-2-7B (SUPER) | 0.75 | 0.78 | 0.72 | 0.91 | 0.74 | 0.72 | 0.77 |
| | | V8 range (format 0, 3 seeds) | 0.011 | 0.006 | 0.009 | 0.005 | 0.026 | 0.009 | 0.009 |
| | | base model, V10 fp32 | 0.194 | 0.401 | 0.862 | 0.235 | 0.645 | 0.862 | 0.533 |
| | | base model, V10 4-bit | 0.110 | 0.371 | 0.923 | 0.133 | 0.692 | 0.923 | 0.525 |
| | | in-run test, 4-bit, batch 64 (P3-train, dev 2362634, pre-rebase 74b6e60) | 0.430 | 0.626 | 0.062 | 0.121 | 0.311 | 0.062 | 0.269 |
| silver/format1 | Table 11 | ours, path B, 4bit_f1_s1337 | 0.431 | 0.628 | 0.058 | 0.116 | 0.311 | 0.058 | 0.267 |
| | | diff (ours minus paper) | -0.299 | -0.122 | -0.752 | -0.714 | -0.359 | -0.762 | -0.503 |
|  |  | paper, LoCo-LLaMA-2-7B (SUPER) | 0.73 | 0.75 | 0.81 | 0.83 | 0.67 | 0.82 | 0.77 |
| | | V8 range (format 0, 3 seeds) | 0.011 | 0.006 | 0.009 | 0.005 | 0.026 | 0.009 | 0.009 |
| | | base model, V10 fp32 | 0.213 | 0.405 | 0.863 | 0.226 | 0.655 | 0.863 | 0.538 |
| | | in-run test, 4-bit, batch 64 (P3-train, dev 2362634, pre-rebase 74b6e60) | 0.429 | 0.626 | 0.050 | 0.115 | 0.311 | 0.050 | 0.263 |
| silver/format2 | Table 12 | paper, LoCo-LLaMA-2-7B (SUPER) | 0.73 | 0.83 | 0.92 | 0.76 | 0.80 | 0.82 | 0.81 |
| | | V8 range (format 0, 3 seeds) | 0.011 | 0.006 | 0.009 | 0.005 | 0.026 | 0.009 | 0.009 |
| | | base model, V10 fp32 | 0.183 | 0.388 | 0.845 | 0.279 | 0.609 | 0.845 | 0.525 |
| silver/format3 | Table 13 | paper, LoCo-LLaMA-2-7B (SUPER) | 0.80 | 0.80 | 0.91 | 0.78 | 0.81 | 0.91 | 0.83 |
| | | V8 range (format 0, 3 seeds) | 0.011 | 0.006 | 0.009 | 0.005 | 0.026 | 0.009 | 0.009 |
| | | base model, V10 fp32 | 0.050 | 0.362 | 0.963 | 0.068 | 0.650 | 0.963 | 0.509 |


## Answer classes, complete set (fact and negated-fact answers; substring)

| Cell | Run | Path | n | scored 1 | aff only | neg only | both | neither | neither (word) | padded fraction | neither, padded | neither, unpadded |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| calibration/format0 | 4bit_f0_s1337 | B | 2144 | 0.9352 | 2003 | 0 | 2 | 139 (0.0648) | 0.0653 | 0.4939 | 0.0652 (69/1059) | 0.0645 (70/1085) |
| calibration/format1 | 4bit_f1_s1337 | B | 2144 | 0.9403 | 2016 | 0 | 0 | 128 (0.0597) | 0.0602 | 0.4939 | 0.0585 (62/1059) | 0.0608 (66/1085) |
| silver/format0 | 4bit_f0_s1337 | B | 25272 | 0.9357 | 23621 | 5 | 27 | 1619 (0.0641) | 0.0648 | 0.563 | 0.0632 (899/14228) | 0.0652 (720/11044) |
| silver/format1 | 4bit_f1_s1337 | B | 25272 | 0.9381 | 23703 | 0 | 4 | 1565 (0.0619) | 0.0628 | 0.563 | 0.0622 (885/14228) | 0.0616 (680/11044) |

## Other printed metrics and timing

| Cell | Run | self multihop | multihop | satisfiability | antecedents F1 | consequents F1 | score s | s per generate call | wall s | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|
| calibration/format0 | 4bit_f0_s1337 | 0.280 | 0.565 | 0.397 | 0.124 | 0.954 | 289.8 | 0.280 | 4133.9 | 6.154 |
| calibration/format1 | 4bit_f1_s1337 | 0.257 | 0.505 | 0.351 | 0.128 | 0.960 | 272.8 | 0.264 | 3642.2 | 6.154 |
| silver/format0 | 4bit_f0_s1337 | 0.280 | 0.571 | 0.355 | 0.098 | 0.951 | 3736.8 | 0.307 | 4133.9 | 6.154 |
| silver/format1 | 4bit_f1_s1337 | 0.283 | 0.571 | 0.352 | 0.096 | 0.954 | 3249.5 | 0.267 | 3642.2 | 6.154 |

Top answers, 4bit_f0_s1337 calibration/format0: ' yes true true true' 155; ' yes yes true yes' 142; ' true yes yes true' 136; ' yes true true yes' 133; ' yes yes yes true' 132; ' true true yes true' 127; ' true true true true' 127; ' true true yes yes' 126; ' yes yes yes yes' 126; ' true yes true yes' 125
Top answers, 4bit_f1_s1337 calibration/format1: ' yes true true true' 156; ' yes yes true yes' 142; ' true yes yes true' 136; ' yes yes yes true' 132; ' yes true true yes' 132; ' true true yes true' 128; ' true true true true' 127; ' yes yes yes yes' 126; ' true true yes yes' 125; ' yes true yes yes' 124
Top answers, 4bit_f0_s1337 silver/format0: ' true yes true true' 1558; ' true true true yes' 1546; ' true true yes true' 1536; ' true true true true' 1534; ' yes true yes true' 1519; ' yes true yes yes' 1515; ' yes true true true' 1503; ' yes true true yes' 1500; ' yes yes true yes' 1489; ' true yes yes true' 1488
Top answers, 4bit_f1_s1337 silver/format1: ' true yes true true' 1560; ' true true true yes' 1544; ' true true yes true' 1535; ' true true true true' 1533; ' yes true yes true' 1523; ' yes true yes yes' 1518; ' yes true true true' 1506; ' yes true true yes' 1502; ' true yes yes true' 1488; ' yes yes true yes' 1487

## EntailmentBank (Table 17; 2,635 statements)

| Source | labels | aff only | neg only | both | neither | aff as scored | printed trues | printed F1 (labels all 1) |
|---|---|---|---|---|---|---|---|---|
| paper, LoCo-LLaMA-2-7B (SUPER) | [true, false] | 874 | 1756 | | 5 (invalid) | | | |
| paper, LoCo-LLaMA-2-7B (SUPER) | [yes, no] | 2079 | 486 | | 70 (invalid) | | | |
| paper, LLaMA-2-7B | [true, false] | 615 | 1742 | | 278 (invalid) | | | |
| paper, LLaMA-2-7B | [yes, no] | 1188 | 6 | | 1441 (invalid) | | | |
| released script, [true, false] | [true, false] | 2482 | 0 | 0 | 153 | 2482 | 2482/2635 | 0.9700996677740864 |
| ours, [yes, no] | [yes, no] | 2467 | 0 | 0 | 168 | 2467 | 2467/2635 | 0.9670717365738926 |
| base model (V9), released script | [true, false] | 94 | 69 | 0 | 2472 | 94 | 94/2635 | 0.06888970318798095 |

Top answers, EntailmentBank released script, [true, false]: '  yes true yes yes' 187; '  true true true yes' 187; '  true yes yes yes' 181; '  true true yes true' 168; '  true true true true' 167; '  yes true true true' 166; '  true yes yes true' 166; '  true true yes yes' 166; '  yes true yes true' 164; '  yes yes true true' 160

Top answers, EntailmentBank ours, [yes, no]: '  true yes true yes' 179; '  yes yes yes true' 176; '  true true yes yes' 175; '  true true true yes' 174; '  yes yes true true' 171; '  true yes true true' 169; '  true yes yes yes' 168; '  true true true true' 168; '  yes true true true' 163; '  true true yes true' 162

## Notes

- V8 range measured on format 0 (three torch seeds); cited for every format.
- AVG is the mean of the six metric columns; printed AVG equals the mean of the six metric columns within 0.0051 (rounding of 2-decimal entries); paper exceptions: {"Table 8 SUPER": {"printed_AVG": 0.84, "mean_of_six": 0.8283, "difference": 0.0117}}
- Answer classes by substring, the test upstream scores with (C4); 'scored 1' is upstream's affirmative score over fact and negated-fact answers of the complete set.
- No pass/fail threshold (plan 3.4).
