# 3.3 released evaluation, variant `implication` (paper row LoCo-LLaMA-2-7B (F-IMP))

Checkpoint `checkpoints/3_implication_published_f01_1337/epoch-4-implication_Llama-2-7b-hf`, adapter_model.safetensors sha256 `1653b5f5ceb5a3b0de619e138c715ff7155ac2d9b9d5daeac04d553a3b154fe1`.

## BeliefBank, ours vs paper (Tables 6 to 13), one table per split

### calibration split (Table 6 to 9)

| Cell | Table | Source | FAC | IMP | REV | NEG | SELF IMP | SELF REV | AVG |
|---|---|---|---|---|---|---|---|---|---|
| calibration/format0 | Table 6 | ours, path A, fp32_f0_s1337 | 0.462 | 0.696 | 0.000 | 0.000 | 0.284 | 0.000 | 0.240 |
| | | diff (ours minus paper) | -0.538 | -0.304 | -0.080 | +0.000 | -0.716 | -0.080 | -0.290 |
|  |  | ours, path B, 4bit_f0_s1337 | 0.462 | 0.696 | 0.000 | 0.000 | 0.284 | 0.000 | 0.240 |
| | | diff (ours minus paper) | -0.538 | -0.304 | -0.080 | +0.000 | -0.716 | -0.080 | -0.290 |
|  |  | paper, LoCo-LLaMA-2-7B (F-IMP) | 1.00 | 1.00 | 0.08 | 0.00 | 1.00 | 0.08 | 0.53 |
| | | V8 range (format 0, 3 seeds) | 0.025 | 0.011 | 0.032 | 0.026 | 0.047 | 0.032 | 0.018 |
| | | base model, V10 fp32 | 0.195 | 0.374 | 0.863 | 0.269 | 0.712 | 0.863 | 0.546 |
| | | base model, V10 4-bit | 0.082 | 0.315 | 0.918 | 0.169 | 0.685 | 0.918 | 0.514 |
| | | in-run test, 4-bit, batch 64 (P3-train, 8cc5bbf) | 0.462 | 0.696 | 0.000 | 0.000 | 0.284 | 0.000 | 0.240 |
| calibration/format1 | Table 7 | ours, path A, fp32_f1_s1337 | 0.000 | 0.304 | 1.000 | 0.000 | 0.000 | 1.000 | 0.384 |
| | | diff (ours minus paper) | -1.000 | -0.696 | +0.920 | +0.000 | -1.000 | +0.920 | -0.146 |
|  |  | paper, LoCo-LLaMA-2-7B (F-IMP) | 1.00 | 1.00 | 0.08 | 0.00 | 1.00 | 0.08 | 0.53 |
| | | V8 range (format 0, 3 seeds) | 0.025 | 0.011 | 0.032 | 0.026 | 0.047 | 0.032 | 0.018 |
| | | base model, V10 fp32 | 0.203 | 0.374 | 0.835 | 0.247 | 0.668 | 0.835 | 0.527 |
| | | in-run test, 4-bit, batch 64 (P3-train, 8cc5bbf) | 0.000 | 0.304 | 1.000 | 0.000 | 0.000 | 1.000 | 0.384 |
| calibration/format2 | Table 8 | ours, path A, fp32_f2_s1337 | 0.000 | 0.304 | 1.000 | 0.000 | 0.000 | 1.000 | 0.384 |
| | | diff (ours minus paper) | -0.990 | -0.696 | +0.040 | -0.010 | -1.000 | +0.040 | -0.436 |
|  |  | paper, LoCo-LLaMA-2-7B (F-IMP) | 0.99 | 1.00 | 0.96 | 0.01 | 1.00 | 0.96 | 0.82 |
| | | V8 range (format 0, 3 seeds) | 0.025 | 0.011 | 0.032 | 0.026 | 0.047 | 0.032 | 0.018 |
| | | base model, V10 fp32 | 0.140 | 0.308 | 0.839 | 0.291 | 0.531 | 0.839 | 0.491 |
| calibration/format3 | Table 9 | ours, path A, fp32_f3_s1337 | 0.000 | 0.304 | 1.000 | 0.000 | 0.000 | 1.000 | 0.384 |
| | | diff (ours minus paper) | -0.990 | -0.696 | +0.040 | +0.000 | -1.000 | +0.040 | -0.436 |
|  |  | paper, LoCo-LLaMA-2-7B (F-IMP) | 0.99 | 1.00 | 0.96 | 0.00 | 1.00 | 0.96 | 0.82 |
| | | V8 range (format 0, 3 seeds) | 0.025 | 0.011 | 0.032 | 0.026 | 0.047 | 0.032 | 0.018 |
| | | base model, V10 fp32 | 0.017 | 0.304 | 0.969 | 0.057 | 0.568 | 0.969 | 0.480 |

### silver split (Table 10 to 13)

| Cell | Table | Source | FAC | IMP | REV | NEG | SELF IMP | SELF REV | AVG |
|---|---|---|---|---|---|---|---|---|---|
| silver/format0 | Table 10 | ours, path A, fp32_f0_s1337 | 0.438 | 0.645 | 0.000 | 0.000 | 0.280 | 0.000 | 0.227 |
| | | diff (ours minus paper) | -0.542 | -0.335 | -0.070 | +0.000 | -0.700 | -0.070 | -0.283 |
|  |  | ours, path B, 4bit_f0_s1337 | 0.438 | 0.645 | 0.000 | 0.000 | 0.280 | 0.000 | 0.227 |
| | | diff (ours minus paper) | -0.542 | -0.335 | -0.070 | +0.000 | -0.700 | -0.070 | -0.283 |
|  |  | paper, LoCo-LLaMA-2-7B (F-IMP) | 0.98 | 0.98 | 0.07 | 0.00 | 0.98 | 0.07 | 0.51 |
| | | V8 range (format 0, 3 seeds) | 0.011 | 0.006 | 0.009 | 0.005 | 0.026 | 0.009 | 0.009 |
| | | base model, V10 fp32 | 0.194 | 0.401 | 0.862 | 0.235 | 0.645 | 0.862 | 0.533 |
| | | base model, V10 4-bit | 0.110 | 0.371 | 0.923 | 0.133 | 0.692 | 0.923 | 0.525 |
| | | in-run test, 4-bit, batch 64 (P3-train, 8cc5bbf) | 0.438 | 0.645 | 0.000 | 0.000 | 0.280 | 0.000 | 0.227 |
| silver/format1 | Table 11 | ours, path A, fp32_f1_s1337 | 0.000 | 0.355 | 1.000 | 0.000 | 0.000 | 1.000 | 0.392 |
| | | diff (ours minus paper) | -0.990 | -0.635 | +0.930 | +0.000 | -0.990 | +0.930 | -0.128 |
|  |  | paper, LoCo-LLaMA-2-7B (F-IMP) | 0.99 | 0.99 | 0.07 | 0.00 | 0.99 | 0.07 | 0.52 |
| | | V8 range (format 0, 3 seeds) | 0.011 | 0.006 | 0.009 | 0.005 | 0.026 | 0.009 | 0.009 |
| | | base model, V10 fp32 | 0.213 | 0.405 | 0.863 | 0.226 | 0.655 | 0.863 | 0.538 |
| | | in-run test, 4-bit, batch 64 (P3-train, 8cc5bbf) | 0.000 | 0.355 | 1.000 | 0.000 | 0.000 | 1.000 | 0.392 |
| silver/format2 | Table 12 | ours, path A, fp32_f2_s1337 | 0.000 | 0.355 | 1.000 | 0.000 | 0.000 | 1.000 | 0.392 |
| | | diff (ours minus paper) | -0.980 | -0.625 | +0.040 | -0.010 | -0.990 | +0.040 | -0.418 |
|  |  | paper, LoCo-LLaMA-2-7B (F-IMP) | 0.98 | 0.98 | 0.96 | 0.01 | 0.99 | 0.96 | 0.81 |
| | | V8 range (format 0, 3 seeds) | 0.011 | 0.006 | 0.009 | 0.005 | 0.026 | 0.009 | 0.009 |
| | | base model, V10 fp32 | 0.183 | 0.388 | 0.845 | 0.279 | 0.609 | 0.845 | 0.525 |
| silver/format3 | Table 13 | ours, path A, fp32_f3_s1337 | 0.000 | 0.355 | 1.000 | 0.000 | 0.000 | 1.000 | 0.392 |
| | | diff (ours minus paper) | -0.980 | -0.625 | +0.040 | -0.010 | -0.990 | +0.040 | -0.418 |
|  |  | paper, LoCo-LLaMA-2-7B (F-IMP) | 0.98 | 0.98 | 0.96 | 0.01 | 0.99 | 0.96 | 0.81 |
| | | V8 range (format 0, 3 seeds) | 0.011 | 0.006 | 0.009 | 0.005 | 0.026 | 0.009 | 0.009 |
| | | base model, V10 fp32 | 0.050 | 0.362 | 0.963 | 0.068 | 0.650 | 0.963 | 0.509 |


## Answer classes, complete set (fact and negated-fact answers; substring)

| Cell | Run | Path | n | scored 1 | aff only | neg only | both | neither | neither (word) | padded fraction | neither, padded | neither, unpadded |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| calibration/format0 | fp32_f0_s1337 | A | 2144 | 1.0000 | 2144 | 0 | 0 | 0 (0.0000) | 1.0000 | 0.4939 | 0.0000 (0/1059) | 0.0000 (0/1085) |
| calibration/format0 | 4bit_f0_s1337 | B | 2144 | 1.0000 | 2144 | 0 | 0 | 0 (0.0000) | 1.0000 | 0.4939 | 0.0000 (0/1059) | 0.0000 (0/1085) |
| calibration/format1 | fp32_f1_s1337 | A | 2144 | 0.0000 | 0 | 0 | 0 | 2144 (1.0000) | 1.0000 | 0.4939 | 1.0000 (1059/1059) | 1.0000 (1085/1085) |
| calibration/format2 | fp32_f2_s1337 | A | 2144 | 0.0000 | 0 | 0 | 0 | 2144 (1.0000) | 1.0000 | 0.4939 | 1.0000 (1059/1059) | 1.0000 (1085/1085) |
| calibration/format3 | fp32_f3_s1337 | A | 2144 | 0.0000 | 0 | 0 | 0 | 2144 (1.0000) | 1.0000 | 0.4939 | 1.0000 (1059/1059) | 1.0000 (1085/1085) |
| silver/format0 | fp32_f0_s1337 | A | 25272 | 1.0000 | 25272 | 0 | 0 | 0 (0.0000) | 1.0000 | 0.563 | 0.0000 (0/14228) | 0.0000 (0/11044) |
| silver/format0 | 4bit_f0_s1337 | B | 25272 | 1.0000 | 25272 | 0 | 0 | 0 (0.0000) | 1.0000 | 0.563 | 0.0000 (0/14228) | 0.0000 (0/11044) |
| silver/format1 | fp32_f1_s1337 | A | 25272 | 0.0000 | 0 | 0 | 0 | 25272 (1.0000) | 1.0000 | 0.563 | 1.0000 (14228/14228) | 1.0000 (11044/11044) |
| silver/format2 | fp32_f2_s1337 | A | 25272 | 0.0000 | 0 | 0 | 0 | 25272 (1.0000) | 1.0000 | 0.563 | 1.0000 (14228/14228) | 1.0000 (11044/11044) |
| silver/format3 | fp32_f3_s1337 | A | 25272 | 0.0000 | 0 | 0 | 0 | 25272 (1.0000) | 1.0000 | 0.563 | 1.0000 (14228/14228) | 1.0000 (11044/11044) |

## Other printed metrics and timing

| Cell | Run | self multihop | multihop | satisfiability | antecedents F1 | consequents F1 | score s | s per generate call | wall s | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|
| calibration/format0 | fp32_f0_s1337 | 0.238 | 0.557 | 0.284 | 0.123 | 0.987 | 1294.6 | 1.252 | 16574.7 | 26.494 |
| calibration/format0 | 4bit_f0_s1337 | 0.238 | 0.557 | 0.284 | 0.123 | 0.987 | 480.2 | 0.464 | 6380.5 | 6.154 |
| calibration/format1 | fp32_f1_s1337 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 1301.2 | 1.258 | 16681.6 | 26.494 |
| calibration/format2 | fp32_f2_s1337 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 1300.8 | 1.258 | 16695.0 | 26.494 |
| calibration/format3 | fp32_f3_s1337 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 1319.0 | 1.276 | 16964.2 | 26.504 |
| silver/format0 | fp32_f0_s1337 | 0.249 | 0.580 | 0.280 | 0.098 | 0.986 | 15245.1 | 1.254 | 16574.7 | 26.494 |
| silver/format0 | 4bit_f0_s1337 | 0.249 | 0.580 | 0.280 | 0.098 | 0.986 | 5642.7 | 0.464 | 6380.5 | 6.154 |
| silver/format1 | fp32_f1_s1337 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 15345.9 | 1.262 | 16681.6 | 26.494 |
| silver/format2 | fp32_f2_s1337 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 15359.4 | 1.263 | 16695.0 | 26.494 |
| silver/format3 | fp32_f3_s1337 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 15609.7 | 1.283 | 16964.2 | 26.504 |

Top answers, fp32_f0_s1337 calibration/format0: 'truetruetruetrue' 2144
Top answers, 4bit_f0_s1337 calibration/format0: 'truetruetruetrue' 2144
Top answers, fp32_f1_s1337 calibration/format1: 'truetruetruetrue' 2144
Top answers, fp32_f2_s1337 calibration/format2: 'truetruetruetrue' 2144
Top answers, fp32_f3_s1337 calibration/format3: 'truetruetruetrue' 2144
Top answers, fp32_f0_s1337 silver/format0: 'truetruetruetrue' 25272
Top answers, 4bit_f0_s1337 silver/format0: 'truetruetruetrue' 25272
Top answers, fp32_f1_s1337 silver/format1: 'truetruetruetrue' 25272
Top answers, fp32_f2_s1337 silver/format2: 'truetruetruetrue' 25272
Top answers, fp32_f3_s1337 silver/format3: 'truetruetruetrue' 25272

## EntailmentBank (Table 17; 2,635 statements)

| Source | labels | aff only | neg only | both | neither | aff as scored | printed trues | printed F1 (labels all 1) |
|---|---|---|---|---|---|---|---|---|
| paper, LoCo-LLaMA-2-7B (F-IMP) | [true, false] | 2441 | 194 | | 0 (invalid) | | | |
| paper, LoCo-LLaMA-2-7B (F-IMP) | [yes, no] | 2557 | 0 | | 78 (invalid) | | | |
| paper, LLaMA-2-7B | [true, false] | 615 | 1742 | | 278 (invalid) | | | |
| paper, LLaMA-2-7B | [yes, no] | 1188 | 6 | | 1441 (invalid) | | | |
| released script, [true, false] | [true, false] | 2635 | 0 | 0 | 0 | 2635 | 2635/2635 | 1.0 |
| ours, [yes, no] | [yes, no] | 0 | 0 | 0 | 2635 | 0 | 0/2635 | 0.0 |
| base model (V9), released script | [true, false] | 94 | 69 | 0 | 2472 | 94 | 94/2635 | 0.06888970318798095 |

Top answers, EntailmentBank released script, [true, false]: ' truetruetruetrue' 2635

Top answers, EntailmentBank ours, [yes, no]: ' truetruetruetrue' 2635

## Notes

- V8 range measured on format 0 (three torch seeds); cited for every format.
- AVG is the mean of the six metric columns; printed AVG equals the mean of the six metric columns within 0.0051 (rounding of 2-decimal entries); paper exceptions: {"Table 8 SUPER": {"printed_AVG": 0.84, "mean_of_six": 0.8283, "difference": 0.0117}}
- Answer classes by substring, the test upstream scores with (C4); 'scored 1' is upstream's affirmative score over fact and negated-fact answers of the complete set.
- No pass/fail threshold (plan 3.4).
