# 3.3-implication-ep3 released evaluation, variant `implication` (paper row LoCo-LLaMA-2-7B (F-IMP))

Read against the epoch-4 rows in `results/p3/implication/summary_implication.md`; the rows below are not part of that file.

Checkpoint `checkpoints/3_implication_published_f01_1337/epoch-3-implication_Llama-2-7b-hf`, adapter_model.safetensors sha256 `74d0a70f168e0e149b97574169d28d31ba27d5d7e5fd404b3c6329212f1fee46`.

## BeliefBank, ours vs paper (Tables 6 to 13), one table per split

### calibration split (Table 6 to 9)

| Cell | Table | Source | FAC | IMP | REV | NEG | SELF IMP | SELF REV | AVG |
|---|---|---|---|---|---|---|---|---|---|
| calibration/format0 | Table 6 | ours, path B, 4bit_f0_s1337 | 0.997 | 0.998 | 0.959 | 0.007 | 0.998 | 0.959 | 0.819 |
| | | diff (ours minus paper) | -0.003 | -0.002 | +0.879 | +0.007 | -0.002 | +0.879 | +0.289 |
|  |  | paper, LoCo-LLaMA-2-7B (F-IMP) | 1.00 | 1.00 | 0.08 | 0.00 | 1.00 | 0.08 | 0.53 |
| | | V8 range (format 0, 3 seeds) | 0.025 | 0.011 | 0.032 | 0.026 | 0.047 | 0.032 | 0.018 |
| | | base model, V10 fp32 | 0.195 | 0.374 | 0.863 | 0.269 | 0.712 | 0.863 | 0.546 |
| | | base model, V10 4-bit | 0.082 | 0.315 | 0.918 | 0.169 | 0.685 | 0.918 | 0.514 |
| calibration/format1 | Table 7 | ours, path B, 4bit_f1_s1337 | 0.994 | 0.998 | 0.959 | 0.007 | 0.998 | 0.959 | 0.819 |
| | | diff (ours minus paper) | -0.006 | -0.002 | +0.879 | +0.007 | -0.002 | +0.879 | +0.289 |
|  |  | paper, LoCo-LLaMA-2-7B (F-IMP) | 1.00 | 1.00 | 0.08 | 0.00 | 1.00 | 0.08 | 0.53 |
| | | V8 range (format 0, 3 seeds) | 0.025 | 0.011 | 0.032 | 0.026 | 0.047 | 0.032 | 0.018 |
| | | base model, V10 fp32 | 0.203 | 0.374 | 0.835 | 0.247 | 0.668 | 0.835 | 0.527 |
| calibration/format2 | Table 8 | paper, LoCo-LLaMA-2-7B (F-IMP) | 0.99 | 1.00 | 0.96 | 0.01 | 1.00 | 0.96 | 0.82 |
| | | V8 range (format 0, 3 seeds) | 0.025 | 0.011 | 0.032 | 0.026 | 0.047 | 0.032 | 0.018 |
| | | base model, V10 fp32 | 0.140 | 0.308 | 0.839 | 0.291 | 0.531 | 0.839 | 0.491 |
| calibration/format3 | Table 9 | paper, LoCo-LLaMA-2-7B (F-IMP) | 0.99 | 1.00 | 0.96 | 0.00 | 1.00 | 0.96 | 0.82 |
| | | V8 range (format 0, 3 seeds) | 0.025 | 0.011 | 0.032 | 0.026 | 0.047 | 0.032 | 0.018 |
| | | base model, V10 fp32 | 0.017 | 0.304 | 0.969 | 0.057 | 0.568 | 0.969 | 0.480 |

### silver split (Table 10 to 13)

| Cell | Table | Source | FAC | IMP | REV | NEG | SELF IMP | SELF REV | AVG |
|---|---|---|---|---|---|---|---|---|---|
| silver/format0 | Table 10 | paper, LoCo-LLaMA-2-7B (F-IMP) | 0.98 | 0.98 | 0.07 | 0.00 | 0.98 | 0.07 | 0.51 |
| | | V8 range (format 0, 3 seeds) | 0.011 | 0.006 | 0.009 | 0.005 | 0.026 | 0.009 | 0.009 |
| | | base model, V10 fp32 | 0.194 | 0.401 | 0.862 | 0.235 | 0.645 | 0.862 | 0.533 |
| | | base model, V10 4-bit | 0.110 | 0.371 | 0.923 | 0.133 | 0.692 | 0.923 | 0.525 |
| silver/format1 | Table 11 | paper, LoCo-LLaMA-2-7B (F-IMP) | 0.99 | 0.99 | 0.07 | 0.00 | 0.99 | 0.07 | 0.52 |
| | | V8 range (format 0, 3 seeds) | 0.011 | 0.006 | 0.009 | 0.005 | 0.026 | 0.009 | 0.009 |
| | | base model, V10 fp32 | 0.213 | 0.405 | 0.863 | 0.226 | 0.655 | 0.863 | 0.538 |
| silver/format2 | Table 12 | paper, LoCo-LLaMA-2-7B (F-IMP) | 0.98 | 0.98 | 0.96 | 0.01 | 0.99 | 0.96 | 0.81 |
| | | V8 range (format 0, 3 seeds) | 0.011 | 0.006 | 0.009 | 0.005 | 0.026 | 0.009 | 0.009 |
| | | base model, V10 fp32 | 0.183 | 0.388 | 0.845 | 0.279 | 0.609 | 0.845 | 0.525 |
| silver/format3 | Table 13 | paper, LoCo-LLaMA-2-7B (F-IMP) | 0.98 | 0.98 | 0.96 | 0.01 | 0.99 | 0.96 | 0.81 |
| | | V8 range (format 0, 3 seeds) | 0.011 | 0.006 | 0.009 | 0.005 | 0.026 | 0.009 | 0.009 |
| | | base model, V10 fp32 | 0.050 | 0.362 | 0.963 | 0.068 | 0.650 | 0.963 | 0.509 |


## Answer classes, complete set (fact and negated-fact answers; substring)

| Cell | Run | Path | n | scored 1 | aff only | neg only | both | neither | neither (word) | padded fraction | neither, padded | neither, unpadded |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| calibration/format0 | 4bit_f0_s1337 | B | 2144 | 0.3036 | 647 | 1 | 4 | 1492 (0.6959) | 0.6959 | 0.4939 | 0.6100 (646/1059) | 0.7797 (846/1085) |
| calibration/format1 | 4bit_f1_s1337 | B | 2144 | 0.3022 | 641 | 15 | 7 | 1481 (0.6908) | 0.6954 | 0.4939 | 0.6053 (641/1059) | 0.7742 (840/1085) |

## Other printed metrics and timing

| Cell | Run | self multihop | multihop | satisfiability | antecedents F1 | consequents F1 | score s | s per generate call | wall s | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|
| calibration/format0 | 4bit_f0_s1337 | 1.000 | 1.000 | 1.000 | 1.000 | 0.998 | 271.6 | 0.263 | 382.1 | 6.154 |
| calibration/format1 | 4bit_f1_s1337 | 1.000 | 1.000 | 1.000 | 0.989 | 0.998 | 271.0 | 0.262 | 387.0 | 6.154 |

Top answers, 4bit_f0_s1337 calibration/format0: ' true true true true' 628; ' is true true true' 2; ' false true true true' 2; ' c c c c' 2; '. true true true' 2; ' true true\n true' 1; ' b B c a' 1; ' ch C arav' 1; ' fog a frut' 1; ' b- a p' 1
Top answers, 4bit_f1_s1337 calibration/format1: ' yes yes yes yes' 613; ' yes  yes yes' 3; ' Yes yes yes yes' 2; ', c c a' 2; ' yes yes no yes' 2; ' yes no yes yes' 2; ' c c c c' 2; '. yes yes yes' 2; ' yes yes\n yes' 1; ' yes yes yes Yes' 1

## EntailmentBank (Table 17; 2,635 statements)

| Source | labels | aff only | neg only | both | neither | aff as scored | printed trues | printed F1 (labels all 1) |
|---|---|---|---|---|---|---|---|---|
| paper, LoCo-LLaMA-2-7B (F-IMP) | [true, false] | 2441 | 194 | | 0 (invalid) | | | |
| paper, LoCo-LLaMA-2-7B (F-IMP) | [yes, no] | 2557 | 0 | | 78 (invalid) | | | |
| paper, LLaMA-2-7B | [true, false] | 615 | 1742 | | 278 (invalid) | | | |
| paper, LLaMA-2-7B | [yes, no] | 1188 | 6 | | 1441 (invalid) | | | |
| base model (V9), released script | [true, false] | 94 | 69 | 0 | 2472 | 94 | 94/2635 | 0.06888970318798095 |

## Notes

- V8 range measured on format 0 (three torch seeds); cited for every format.
- AVG is the mean of the six metric columns; printed AVG equals the mean of the six metric columns within 0.0051 (rounding of 2-decimal entries); paper exceptions: {"Table 8 SUPER": {"printed_AVG": 0.84, "mean_of_six": 0.8283, "difference": 0.0117}}
- Answer classes by substring, the test upstream scores with (C4); 'scored 1' is upstream's affirmative score over fact and negated-fact answers of the complete set.
- No pass/fail threshold (plan 3.4).
