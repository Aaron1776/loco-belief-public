Row sets per cell. 'pinned - modern' cells marked * exceed the V8 range (format 0, same split).

| Cell | Source | FAC | IMP | REV | NEG | SELF IMP | SELF REV | AVG |
|---|---|---|---|---|---|---|---|---|
| calibration/format0 fp32 (Table 6) | pinned-hf | 0.185 | 0.358 | 0.862 | 0.269 | 0.636 | 0.862 | 0.529 |
| | modern (V10) | 0.195 | 0.374 | 0.863 | 0.269 | 0.712 | 0.863 | 0.546 |
| | paper | 0.43 | 0.63 | 0.33 | 0.38 | 0.29 | 0.39 | 0.41 |
| | V8 range | 0.025 | 0.011 | 0.032 | 0.026 | 0.047 | 0.032 | 0.018 |
| | pinned - modern | -0.010 | -0.016* | -0.001 | +0.000 | -0.076* | -0.001 | -0.017 |
| | pinned - paper | -0.245 | -0.272 | +0.532 | -0.111 | +0.346 | +0.472 | +0.119 |
| silver/format0 fp32 (Table 10) | pinned-hf | 0.200 | 0.405 | 0.862 | 0.242 | 0.652 | 0.862 | 0.537 |
| | modern (V10) | 0.194 | 0.401 | 0.862 | 0.235 | 0.645 | 0.862 | 0.533 |
| | paper | 0.41 | 0.55 | 0.22 | 0.41 | 0.30 | 0.25 | 0.36 |
| | V8 range | 0.011 | 0.006 | 0.009 | 0.005 | 0.026 | 0.009 | 0.009 |
| | pinned - modern | +0.006 | +0.004 | +0.000 | +0.007* | +0.007 | +0.000 | +0.004 |
| | pinned - paper | -0.210 | -0.145 | +0.642 | -0.168 | +0.352 | +0.612 | +0.177 |

D23 gate (fp32, formats 0 to 2, both splits): 3 of 14 metric cells move from modern by more than the V8 range; max |pinned - modern| 0.076

- calibration/format0: exceeding ['IMP', 'SELF_IMP']
- silver/format0: exceeding ['NEG']

| Cell | Stack | scored 1 | neither (substring) | aff only | neg only | both | neither |
|---|---|---|---|---|---|---|---|
| calibration/format0 fp32 | pinned | 0.1567 | 0.7696 | 313 | 158 | 23 | 1650 |
| calibration/format0 fp32 | modern | 0.1539 | 0.7771 | 309 | 148 | 21 | 1666 |
| silver/format0 fp32 | pinned | 0.1399 | 0.7881 | 3280 | 1819 | 256 | 19917 |
| silver/format0 fp32 | modern | 0.1371 | 0.7876 | 3223 | 1904 | 242 | 19903 |

Answer classes by fact type (substring), and generate-call timing:

| Cell | Stack | fact aff/neg/both/neither | negated aff/neg/both/neither | generate calls | s per call |
|---|---|---|---|---|---|
| calibration/format0 fp32 | pinned | 160/72/14/826 | 153/86/9/824 | 1034 | 0.266 |
| calibration/format0 fp32 | modern | 148/72/12/840 | 161/76/9/826 | 1034 | 2.240 |
| silver/format0 fp32 | pinned | 1624/870/138/10004 | 1656/949/118/9913 | 12162 | 0.257 |
| silver/format0 fp32 | modern | 1590/897/138/10011 | 1633/1007/104/9892 | 12162 | 2.249 |

Top answers, pinned, calibration/format0 fp32: '100%' 36; '2. Fact:' 14; '1. True ' 13; '1. It is' 11; '1. The fact' 10; '2. Answer:' 10; '2. Is the' 10; '🙂' 9; '1. true ' 8; '1. false ' 8
Top answers, modern, calibration/format0 fp32: '100%' 32; '🙂' 11; '2. Is the' 11; '2. Fact:' 10; '1) True ' 10; '1. true ' 9; '1. Fact:' 9; '1. True ' 8; '1. It is' 8; '2. What is' 8
Top answers, pinned, silver/format0 fp32: '100%' 384; '2. Fact:' 143; '1. True ' 128; '1. true ' 116; '2. Is the' 110; '1. 2' 102; '�true�.' 87; '1. It is' 86; '1. The fact' 85; '🙂' 84
Top answers, modern, silver/format0 fp32: '100%' 402; '2. Fact:' 124; '1. True ' 113; '1. true ' 111; '2. Is the' 101; '1. The fact' 95; '100%.' 89; '1. 2' 87; '1. It is' 85; '1. Is the' 85

| Run | attention | TF32 override | matmul.allow_tf32 | S-gen-pad | pad id | split equal | wall s | peak GiB | code |
|---|---|---|---|---|---|---|---|---|---|
| fp32_f0_s1337_r2 | eager (no _attn_implementation attribute) | None | False | False | 0 | True | 3834.9 | 25.573 | 07c60a9346021f6e8e0eb86395fc4b66a42b372d |
