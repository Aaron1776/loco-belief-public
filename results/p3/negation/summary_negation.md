# 3.3-negation released evaluation, variant `negation` (paper row LoCo-LLaMA-2-7B (NEG))

Checkpoint `checkpoints/3_negation_published_f01_1337/epoch-4-negation_Llama-2-7b-hf`, adapter_model.safetensors sha256 `c65da65bb60b9c87483debb0383fec0d80f1de60364617e05f6e6a91cf182dcf`.

## BeliefBank, ours vs paper (Tables 6 to 13), one table per split

### calibration split (Table 6 to 9)

| Cell | Table | Source | FAC | IMP | REV | NEG | SELF IMP | SELF REV | AVG |
|---|---|---|---|---|---|---|---|---|---|
| calibration/format0 | Table 6 | ours, path B, 4bit_f0_s1337 | 0.000 | 0.304 | 1.000 | 1.000 | 0.000 | 1.000 | 0.551 |
| | | diff (ours minus paper) | -0.460 | -0.396 | +0.150 | +0.070 | -0.280 | +0.280 | -0.109 |
|  |  | paper, LoCo-LLaMA-2-7B (NEG) | 0.46 | 0.70 | 0.85 | 0.93 | 0.28 | 0.72 | 0.66 |
| | | V8 range (format 0, 3 seeds) | 0.025 | 0.011 | 0.032 | 0.026 | 0.047 | 0.032 | 0.018 |
| | | base model, V10 fp32 | 0.195 | 0.374 | 0.863 | 0.269 | 0.712 | 0.863 | 0.546 |
| | | base model, V10 4-bit | 0.082 | 0.315 | 0.918 | 0.169 | 0.685 | 0.918 | 0.514 |
| | | in-run test, 4-bit, batch 64 (P3-train, dev 758d5c8, pre-rebase 43597cd) | 0.000 | 0.304 | 1.000 | 1.000 | 0.000 | 1.000 | 0.551 |
| calibration/format1 | Table 7 | ours, path B, 4bit_f1_s1337 | 0.462 | 0.696 | 0.000 | 1.000 | 0.284 | 0.000 | 0.407 |
| | | diff (ours minus paper) | +0.372 | +0.366 | +0.000 | +0.300 | -0.536 | +0.000 | +0.087 |
|  |  | paper, LoCo-LLaMA-2-7B (NEG) | 0.09 | 0.33 | 0.00 | 0.70 | 0.82 | 0.00 | 0.32 |
| | | V8 range (format 0, 3 seeds) | 0.025 | 0.011 | 0.032 | 0.026 | 0.047 | 0.032 | 0.018 |
| | | base model, V10 fp32 | 0.203 | 0.374 | 0.835 | 0.247 | 0.668 | 0.835 | 0.527 |
| | | in-run test, 4-bit, batch 64 (P3-train, dev 758d5c8, pre-rebase 43597cd) | 0.462 | 0.696 | 0.000 | 1.000 | 0.284 | 0.000 | 0.407 |
| calibration/format2 | Table 8 | paper, LoCo-LLaMA-2-7B (NEG) | 0.00 | 0.30 | 1.00 | 0.02 | 0.00 | 1.00 | 0.39 |
| | | V8 range (format 0, 3 seeds) | 0.025 | 0.011 | 0.032 | 0.026 | 0.047 | 0.032 | 0.018 |
| | | base model, V10 fp32 | 0.140 | 0.308 | 0.839 | 0.291 | 0.531 | 0.839 | 0.491 |
| calibration/format3 | Table 9 | paper, LoCo-LLaMA-2-7B (NEG) | 0.00 | 0.30 | 1.00 | 0.00 | 0.00 | 1.00 | 0.38 |
| | | V8 range (format 0, 3 seeds) | 0.025 | 0.011 | 0.032 | 0.026 | 0.047 | 0.032 | 0.018 |
| | | base model, V10 fp32 | 0.017 | 0.304 | 0.969 | 0.057 | 0.568 | 0.969 | 0.480 |

### silver split (Table 10 to 13)

| Cell | Table | Source | FAC | IMP | REV | NEG | SELF IMP | SELF REV | AVG |
|---|---|---|---|---|---|---|---|---|---|
| silver/format0 | Table 10 | ours, path B, 4bit_f0_s1337 | 0.003 | 0.356 | 0.999 | 0.999 | 0.900 | 0.999 | 0.709 |
| | | diff (ours minus paper) | -0.437 | -0.284 | +0.139 | +0.079 | +0.620 | +0.279 | +0.069 |
|  |  | paper, LoCo-LLaMA-2-7B (NEG) | 0.44 | 0.64 | 0.86 | 0.92 | 0.28 | 0.72 | 0.64 |
| | | V8 range (format 0, 3 seeds) | 0.011 | 0.006 | 0.009 | 0.005 | 0.026 | 0.009 | 0.009 |
| | | base model, V10 fp32 | 0.194 | 0.401 | 0.862 | 0.235 | 0.645 | 0.862 | 0.533 |
| | | base model, V10 4-bit | 0.110 | 0.371 | 0.923 | 0.133 | 0.692 | 0.923 | 0.525 |
| | | in-run test, 4-bit, batch 64 (P3-train, dev 758d5c8, pre-rebase 43597cd) | 0.001 | 0.355 | 0.999 | 0.999 | 0.611 | 0.999 | 0.661 |
| silver/format1 | Table 11 | ours, path B, 4bit_f1_s1337 | 0.438 | 0.645 | 0.000 | 1.000 | 0.280 | 0.000 | 0.394 |
| | | diff (ours minus paper) | -0.002 | -0.005 | +0.000 | +0.000 | -0.000 | +0.000 | -0.006 |
|  |  | paper, LoCo-LLaMA-2-7B (NEG) | 0.44 | 0.65 | 0.00 | 1.00 | 0.28 | 0.00 | 0.40 |
| | | V8 range (format 0, 3 seeds) | 0.011 | 0.006 | 0.009 | 0.005 | 0.026 | 0.009 | 0.009 |
| | | base model, V10 fp32 | 0.213 | 0.405 | 0.863 | 0.226 | 0.655 | 0.863 | 0.538 |
| | | in-run test, 4-bit, batch 64 (P3-train, dev 758d5c8, pre-rebase 43597cd) | 0.438 | 0.645 | 0.000 | 1.000 | 0.280 | 0.000 | 0.394 |
| silver/format2 | Table 12 | paper, LoCo-LLaMA-2-7B (NEG) | 0.00 | 0.35 | 1.00 | 0.01 | 0.00 | 1.00 | 0.39 |
| | | V8 range (format 0, 3 seeds) | 0.011 | 0.006 | 0.009 | 0.005 | 0.026 | 0.009 | 0.009 |
| | | base model, V10 fp32 | 0.183 | 0.388 | 0.845 | 0.279 | 0.609 | 0.845 | 0.525 |
| silver/format3 | Table 13 | paper, LoCo-LLaMA-2-7B (NEG) | 0.00 | 0.35 | 1.00 | 0.00 | 0.00 | 1.00 | 0.39 |
| | | V8 range (format 0, 3 seeds) | 0.011 | 0.006 | 0.009 | 0.005 | 0.026 | 0.009 | 0.009 |
| | | base model, V10 fp32 | 0.050 | 0.362 | 0.963 | 0.068 | 0.650 | 0.963 | 0.509 |


## Answer classes, complete set (fact and negated-fact answers; substring)

| Cell | Run | Path | n | scored 1 | aff only | neg only | both | neither | neither (word) | padded fraction | neither, padded | neither, unpadded |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| calibration/format0 | 4bit_f0_s1337 | B | 2144 | 0.5000 | 1072 | 0 | 0 | 1072 (0.5000) | 0.5000 | 0.4939 | 0.4976 (527/1059) | 0.5023 (545/1085) |
| calibration/format1 | 4bit_f1_s1337 | B | 2144 | 0.5000 | 1072 | 0 | 0 | 1072 (0.5000) | 0.5000 | 0.4939 | 0.5024 (532/1059) | 0.4977 (540/1085) |
| silver/format0 | 4bit_f0_s1337 | B | 25272 | 0.5003 | 12644 | 0 | 0 | 12628 (0.4997) | 0.4997 | 0.563 | 0.4919 (6999/14228) | 0.5097 (5629/11044) |
| silver/format1 | 4bit_f1_s1337 | B | 25272 | 0.5000 | 12636 | 0 | 0 | 12636 (0.5000) | 0.5000 | 0.563 | 0.5075 (7221/14228) | 0.4903 (5415/11044) |

## Other printed metrics and timing

| Cell | Run | self multihop | multihop | satisfiability | antecedents F1 | consequents F1 | score s | s per generate call | wall s | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|
| calibration/format0 | 4bit_f0_s1337 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 271.2 | 0.262 | 3629.0 | 6.154 |
| calibration/format1 | 4bit_f1_s1337 | 0.238 | 0.557 | 0.284 | 0.123 | 0.987 | 272.6 | 0.264 | 3625.8 | 6.154 |
| silver/format0 | 4bit_f0_s1337 | 0.000 | 0.000 | 1.000 | 0.000 | 0.001 | 3235.5 | 0.266 | 3629.0 | 6.154 |
| silver/format1 | 4bit_f1_s1337 | 0.249 | 0.580 | 0.280 | 0.098 | 0.986 | 3253.7 | 0.268 | 3625.8 | 6.154 |

Top answers, 4bit_f0_s1337 calibration/format0: ' true true true true' 1071; ' yes yes yes yes' 1070; ' yes yes yes Yes' 1; ' yes yes yes,' 1; ' truth true true true' 1
Top answers, 4bit_f1_s1337 calibration/format1: ' true true true true' 1071; ' yes yes yes yes' 1070; ' yes yes yes Yes' 1; ' yes yes yes,' 1; ' truth true true true' 1
Top answers, 4bit_f0_s1337 silver/format0: ' true true true true' 12634; ' yes yes yes yes' 12622; ' true yes yes yes' 7; ' Yes yes yes yes' 3; ' yes yes yes true' 1; ' YES yes yes yes' 1; ' yes yes. yes' 1; ' yes yes yes Yes' 1; ' true absolute true true' 1; ' true truetrue true' 1
Top answers, 4bit_f1_s1337 silver/format1: ' true true true true' 12634; ' yes yes yes yes' 12626; ' true yes yes yes' 6; ' yes yes yes true' 1; ' YES yes yes yes' 1; ' Yes yes yes yes' 1; ' yes yes yes Yes' 1; ' true absolute true true' 1; ' true truetrue true' 1

## EntailmentBank (Table 17; 2,635 statements)

| Source | labels | aff only | neg only | both | neither | aff as scored | printed trues | printed F1 (labels all 1) |
|---|---|---|---|---|---|---|---|---|
| paper, LoCo-LLaMA-2-7B (NEG) | [true, false] | 940 | 0 | | 1695 (invalid) | | | |
| paper, LoCo-LLaMA-2-7B (NEG) | [yes, no] | 2538 | 0 | | 97 (invalid) | | | |
| paper, LLaMA-2-7B | [true, false] | 615 | 1742 | | 278 (invalid) | | | |
| paper, LLaMA-2-7B | [yes, no] | 1188 | 6 | | 1441 (invalid) | | | |
| released script, [true, false] | [true, false] | 50 | 0 | 0 | 2585 | 50 | 50/2635 | 0.037243947858473 |
| ours, [yes, no] | [yes, no] | 2591 | 0 | 0 | 44 | 2591 | 2591/2635 | 0.9915805587447378 |
| base model (V9), released script | [true, false] | 94 | 69 | 0 | 2472 | 94 | 94/2635 | 0.06888970318798095 |

Top answers, EntailmentBank released script, [true, false]: '  yes yes yes yes' 2584; '  true true true true' 44; '  yes true true true' 5; '  yes yes true yes' 1; '  " yes yes yes' 1

Top answers, EntailmentBank ours, [yes, no]: '  yes yes yes yes' 2583; '  true true true true' 44; '  yes true true true' 5; '  yes true yes true' 1; ' . i yes yes' 1; '  " yes yes yes' 1

## Notes

- V8 range measured on format 0 (three torch seeds); cited for every format.
- AVG is the mean of the six metric columns; printed AVG equals the mean of the six metric columns within 0.0051 (rounding of 2-decimal entries); paper exceptions: {"Table 8 SUPER": {"printed_AVG": 0.84, "mean_of_six": 0.8283, "difference": 0.0117}}
- Answer classes by substring, the test upstream scores with (C4); 'scored 1' is upstream's affirmative score over fact and negated-fact answers of the complete set.
- No pass/fail threshold (plan 3.4).
