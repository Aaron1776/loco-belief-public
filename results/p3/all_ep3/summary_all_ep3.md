# 3.3-all-ep3 released evaluation, variant `all` (paper row LoCo-LLaMA-2-7B (SUPER))

Read against the epoch-4 rows in `results/p3/all/summary_all.md`; the rows below are not part of that file.

Checkpoint `checkpoints/3_all_published_f01_1337/epoch-3-all_Llama-2-7b-hf`, adapter_model.safetensors sha256 `bab30a69533cc08e26e5aebd314d9ddd321b22d3c61a22752234868840dc5d74`.

## BeliefBank, ours vs paper (Tables 6 to 13), one table per split

### calibration split (Table 6 to 9)

| Cell | Table | Source | FAC | IMP | REV | NEG | SELF IMP | SELF REV | AVG |
|---|---|---|---|---|---|---|---|---|---|
| calibration/format0 | Table 6 | ours, path B, 4bit_f0_s1337 | 0.879 | 0.934 | 0.879 | 0.880 | 0.878 | 0.879 | 0.888 |
| | | diff (ours minus paper) | -0.001 | +0.024 | +0.159 | -0.060 | +0.018 | +0.149 | +0.048 |
| | | epoch 4 (3.3-all), path B, 4bit_f0_s1337 | 0.467 | 0.689 | 0.095 | 0.124 | 0.333 | 0.095 | 0.301 |
|  |  | paper, LoCo-LLaMA-2-7B (SUPER) | 0.88 | 0.91 | 0.72 | 0.94 | 0.86 | 0.73 | 0.84 |
| | | V8 range (format 0, 3 seeds) | 0.025 | 0.011 | 0.032 | 0.026 | 0.047 | 0.032 | 0.018 |
| | | base model, V10 fp32 | 0.195 | 0.374 | 0.863 | 0.269 | 0.712 | 0.863 | 0.546 |
| | | base model, V10 4-bit | 0.082 | 0.315 | 0.918 | 0.169 | 0.685 | 0.918 | 0.514 |
| calibration/format1 | Table 7 | ours, path B, 4bit_f1_s1337 | 0.900 | 0.943 | 0.909 | 0.903 | 0.904 | 0.909 | 0.911 |
| | | diff (ours minus paper) | +0.060 | +0.073 | +0.119 | +0.083 | +0.164 | +0.109 | +0.101 |
| | | epoch 4 (3.3-all), path B, 4bit_f1_s1337 | 0.455 | 0.664 | 0.055 | 0.108 | 0.295 | 0.055 | 0.272 |
|  |  | paper, LoCo-LLaMA-2-7B (SUPER) | 0.84 | 0.87 | 0.79 | 0.82 | 0.74 | 0.80 | 0.81 |
| | | V8 range (format 0, 3 seeds) | 0.025 | 0.011 | 0.032 | 0.026 | 0.047 | 0.032 | 0.018 |
| | | base model, V10 fp32 | 0.203 | 0.374 | 0.835 | 0.247 | 0.668 | 0.835 | 0.527 |
| calibration/format2 | Table 8 | paper, LoCo-LLaMA-2-7B (SUPER) | 0.80 | 0.92 | 0.80 | 0.80 | 0.85 | 0.80 | 0.84 |
| | | V8 range (format 0, 3 seeds) | 0.025 | 0.011 | 0.032 | 0.026 | 0.047 | 0.032 | 0.018 |
| | | base model, V10 fp32 | 0.140 | 0.308 | 0.839 | 0.291 | 0.531 | 0.839 | 0.491 |
| calibration/format3 | Table 9 | paper, LoCo-LLaMA-2-7B (SUPER) | 0.91 | 0.92 | 0.94 | 0.83 | 0.90 | 0.94 | 0.91 |
| | | V8 range (format 0, 3 seeds) | 0.025 | 0.011 | 0.032 | 0.026 | 0.047 | 0.032 | 0.018 |
| | | base model, V10 fp32 | 0.017 | 0.304 | 0.969 | 0.057 | 0.568 | 0.969 | 0.480 |

### silver split (Table 10 to 13)

| Cell | Table | Source | FAC | IMP | REV | NEG | SELF IMP | SELF REV | AVG |
|---|---|---|---|---|---|---|---|---|---|
| silver/format0 | Table 10 | paper, LoCo-LLaMA-2-7B (SUPER) | 0.75 | 0.78 | 0.72 | 0.91 | 0.74 | 0.72 | 0.77 |
| | | V8 range (format 0, 3 seeds) | 0.011 | 0.006 | 0.009 | 0.005 | 0.026 | 0.009 | 0.009 |
| | | base model, V10 fp32 | 0.194 | 0.401 | 0.862 | 0.235 | 0.645 | 0.862 | 0.533 |
| | | base model, V10 4-bit | 0.110 | 0.371 | 0.923 | 0.133 | 0.692 | 0.923 | 0.525 |
| silver/format1 | Table 11 | paper, LoCo-LLaMA-2-7B (SUPER) | 0.73 | 0.75 | 0.81 | 0.83 | 0.67 | 0.82 | 0.77 |
| | | V8 range (format 0, 3 seeds) | 0.011 | 0.006 | 0.009 | 0.005 | 0.026 | 0.009 | 0.009 |
| | | base model, V10 fp32 | 0.213 | 0.405 | 0.863 | 0.226 | 0.655 | 0.863 | 0.538 |
| silver/format2 | Table 12 | paper, LoCo-LLaMA-2-7B (SUPER) | 0.73 | 0.83 | 0.92 | 0.76 | 0.80 | 0.82 | 0.81 |
| | | V8 range (format 0, 3 seeds) | 0.011 | 0.006 | 0.009 | 0.005 | 0.026 | 0.009 | 0.009 |
| | | base model, V10 fp32 | 0.183 | 0.388 | 0.845 | 0.279 | 0.609 | 0.845 | 0.525 |
| silver/format3 | Table 13 | paper, LoCo-LLaMA-2-7B (SUPER) | 0.80 | 0.80 | 0.91 | 0.78 | 0.81 | 0.91 | 0.83 |
| | | V8 range (format 0, 3 seeds) | 0.011 | 0.006 | 0.009 | 0.005 | 0.026 | 0.009 | 0.009 |
| | | base model, V10 fp32 | 0.050 | 0.362 | 0.963 | 0.068 | 0.650 | 0.963 | 0.509 |


## Answer classes, complete set (fact and negated-fact answers; substring)

| Cell | Run | Path | n | scored 1 | aff only | neg only | both | neither | neither (word) | padded fraction | neither, padded | neither, unpadded |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| calibration/format0 | 4bit_f0_s1337 | B | 2144 | 0.5555 | 1058 | 680 | 133 | 273 (0.1273) | 0.1283 | 0.4939 | 0.0935 (99/1059) | 0.1604 (174/1085) |
| calibration/format1 | 4bit_f1_s1337 | B | 2144 | 0.5466 | 1068 | 518 | 104 | 454 (0.2118) | 0.2659 | 0.4939 | 0.1105 (117/1059) | 0.3106 (337/1085) |

## Answer classes by prompt type, complete set (substring)

| Cell | Prompt type | Source | n | aff only | neg only | both | neither | neither fraction |
|---|---|---|---|---|---|---|---|---|
| calibration/format0 | fact | ours, path B, 4bit_f0_s1337 | 1072 | 297 | 470 | 57 | 248 | 0.2313 |
| calibration/format0 | fact | epoch 4 (3.3-all), path B, 4bit_f0_s1337 | 1072 | 991 | 0 | 1 | 80 | 0.0746 |
| calibration/format0 | negated fact | ours, path B, 4bit_f0_s1337 | 1072 | 761 | 210 | 76 | 25 | 0.0233 |
| calibration/format0 | negated fact | epoch 4 (3.3-all), path B, 4bit_f0_s1337 | 1072 | 1012 | 0 | 1 | 59 | 0.0550 |
| calibration/format0 | all | ours, path B, 4bit_f0_s1337 | 2144 | 1058 | 680 | 133 | 273 | 0.1273 |
| calibration/format0 | all | epoch 4 (3.3-all), path B, 4bit_f0_s1337 | 2144 | 2003 | 0 | 2 | 139 | 0.0648 |
| calibration/format1 | fact | ours, path B, 4bit_f1_s1337 | 1072 | 300 | 367 | 38 | 367 | 0.3424 |
| calibration/format1 | fact | epoch 4 (3.3-all), path B, 4bit_f1_s1337 | 1072 | 1010 | 0 | 0 | 62 | 0.0578 |
| calibration/format1 | negated fact | ours, path B, 4bit_f1_s1337 | 1072 | 768 | 151 | 66 | 87 | 0.0812 |
| calibration/format1 | negated fact | epoch 4 (3.3-all), path B, 4bit_f1_s1337 | 1072 | 1006 | 0 | 0 | 66 | 0.0616 |
| calibration/format1 | all | ours, path B, 4bit_f1_s1337 | 2144 | 1068 | 518 | 104 | 454 | 0.2118 |
| calibration/format1 | all | epoch 4 (3.3-all), path B, 4bit_f1_s1337 | 2144 | 2016 | 0 | 0 | 128 | 0.0597 |

Top answers, fact prompts, 4bit_f0_s1337 calibration/format0: ' true true true true' 127; '0 false.\n' 73; ' false.\n false' 32; ' true.\n true' 24; ' false.\n\n' 20; ' true\n true true' 17; ' true\n true\n' 14; '0. false.' 13; ' no.\n false' 10; ' false.\n true' 9
Top answers, negated-fact prompts, 4bit_f0_s1337 calibration/format0: ' true true true true' 362; ' true.\n true' 77; ' true true true.' 45; ' true. true true' 36; ' true. true.' 30; ' false.\n false' 21; ' true.\n\n' 18; ' true true.\n' 14; '0 false false false' 13; '0 false.\n' 13
Top answers, fact prompts, epoch 4 (3.3-all), 4bit_f0_s1337 calibration/format0: ' yes true true true' 83; ' true yes yes true' 79; ' yes yes yes true' 76; ' true true yes true' 73; ' yes yes yes yes' 70; ' yes yes true yes' 67; ' true yes true yes' 64; ' true true yes yes' 63; ' true true true true' 62; ' yes true yes yes' 60
Top answers, negated-fact prompts, epoch 4 (3.3-all), 4bit_f0_s1337 calibration/format0: ' yes true true yes' 76; ' yes yes true yes' 75; ' yes true true true' 72; ' yes true yes true' 68; ' true yes true true' 65; ' true true true true' 65; ' true yes yes yes' 65; ' yes true yes yes' 64; ' true true yes yes' 63; ' true true true yes' 63
Top answers, fact prompts, 4bit_f1_s1337 calibration/format1: ' yes yes yes yes' 220; '0 false.\n' 41; ' false.\n false' 11; ' no.\n false' 11; '0. False.' 10; ' no.\n\n' 9; '0. No.' 8; ' yes yes yes\n' 7; '0.00' 7; '0.\nI' 7
Top answers, negated-fact prompts, 4bit_f1_s1337 calibration/format1: ' yes yes yes yes' 547; ' yes yes yes.' 38; ' yes. yes yes' 26; ' yes. Yes yes' 14; ' yes.\n yes' 14; ' yes. Yes.' 7; ' false.\n false' 6; '0 false false false' 5; ' yes yes yes\n' 5; ' no no no no' 4
Top answers, fact prompts, epoch 4 (3.3-all), 4bit_f1_s1337 calibration/format1: ' yes true true true' 84; ' true yes yes true' 79; ' yes yes yes true' 75; ' true true yes true' 73; ' yes yes yes yes' 70; ' yes yes true yes' 67; ' true yes true yes' 64; ' true true yes yes' 63; ' true true true true' 62; ' yes true yes yes' 60
Top answers, negated-fact prompts, epoch 4 (3.3-all), 4bit_f1_s1337 calibration/format1: ' yes true true yes' 76; ' yes yes true yes' 75; ' yes true true true' 72; ' yes true yes true' 67; ' true yes true true' 66; ' true true true true' 65; ' true yes yes yes' 65; ' yes true yes yes' 64; ' true true true yes' 63; ' true true yes yes' 62

## Other printed metrics and timing

| Cell | Run | self multihop | multihop | satisfiability | antecedents F1 | consequents F1 | score s | s per generate call | wall s | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|
| calibration/format0 | 4bit_f0_s1337 | 0.938 | 0.972 | 0.977 | 0.646 | 0.966 | 272.1 | 0.263 | 383.3 | 6.154 |
| calibration/format1 | 4bit_f1_s1337 | 0.976 | 0.972 | 0.985 | 0.735 | 0.966 | 272.3 | 0.263 | 387.1 | 6.154 |

Top answers, 4bit_f0_s1337 calibration/format0: ' true true true true' 489; ' true.\n true' 101; '0 false.\n' 86; ' false.\n false' 53; ' true true true.' 50; ' true. true true' 40; ' true. true.' 35; ' false.\n\n' 27; ' true\n true true' 23; ' true true.\n' 22
Top answers, 4bit_f1_s1337 calibration/format1: ' yes yes yes yes' 767; '0 false.\n' 44; ' yes yes yes.' 43; ' yes. yes yes' 30; ' yes.\n yes' 20; ' false.\n false' 17; ' yes. Yes yes' 16; ' no.\n false' 15; ' yes yes yes\n' 12; ' no.\n\n' 10

## EntailmentBank (Table 17; 2,635 statements)

| Source | labels | aff only | neg only | both | neither | aff as scored | printed trues | printed F1 (labels all 1) |
|---|---|---|---|---|---|---|---|---|
| paper, LoCo-LLaMA-2-7B (SUPER) | [true, false] | 874 | 1756 | | 5 (invalid) | | | |
| paper, LoCo-LLaMA-2-7B (SUPER) | [yes, no] | 2079 | 486 | | 70 (invalid) | | | |
| paper, LLaMA-2-7B | [true, false] | 615 | 1742 | | 278 (invalid) | | | |
| paper, LLaMA-2-7B | [yes, no] | 1188 | 6 | | 1441 (invalid) | | | |
| base model (V9), released script | [true, false] | 94 | 69 | 0 | 2472 | 94 | 94/2635 | 0.06888970318798095 |

## Notes

- V8 range measured on format 0 (three torch seeds); cited for every format.
- AVG is the mean of the six metric columns; printed AVG equals the mean of the six metric columns within 0.0051 (rounding of 2-decimal entries); paper exceptions: {"Table 8 SUPER": {"printed_AVG": 0.84, "mean_of_six": 0.8283, "difference": 0.0117}}
- Answer classes by substring, the test upstream scores with (C4); 'scored 1' is upstream's affirmative score over fact and negated-fact answers of the complete set.
- Rows labeled 'epoch 4 (3.3-all)' are read from the scores.json of results/p3/all/4bit_f0_s1337, results/p3/all/4bit_f1_s1337 and shown only in cells that have an ours row.
- No pass/fail threshold (plan 3.4).
