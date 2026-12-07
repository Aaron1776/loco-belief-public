Row sets per cell. 'pinned - modern' cells marked * exceed the V8 range (format 0, same split).

| Cell | Source | FAC | IMP | REV | NEG | SELF IMP | SELF REV | AVG |
|---|---|---|---|---|---|---|---|---|
| calibration/format0 4-bit (Table 6) | pinned-hf | 0.092 | 0.313 | 0.924 | 0.159 | 0.679 | 0.924 | 0.515 |
| | modern (V10) | 0.082 | 0.315 | 0.918 | 0.169 | 0.685 | 0.918 | 0.514 |
| | paper | 0.43 | 0.63 | 0.33 | 0.38 | 0.29 | 0.39 | 0.41 |
| | V8 range | 0.025 | 0.011 | 0.032 | 0.026 | 0.047 | 0.032 | 0.018 |
| | pinned - modern | +0.010 | -0.002 | +0.006 | -0.010 | -0.006 | +0.006 | +0.001 |
| | pinned - paper | -0.338 | -0.317 | +0.594 | -0.221 | +0.389 | +0.534 | +0.105 |




| Cell | Stack | scored 1 | neither (substring) | aff only | neg only | both | neither |
|---|---|---|---|---|---|---|---|
| calibration/format0 4-bit | pinned | 0.0877 | 0.8722 | 182 | 86 | 6 | 1870 |
| calibration/format0 4-bit | modern | 0.0919 | 0.8703 | 194 | 81 | 3 | 1866 |

Answer classes by fact type (substring), and generate-call timing:

| Cell | Stack | fact aff/neg/both/neither | negated aff/neg/both/neither | generate calls | s per call |
|---|---|---|---|---|---|
| calibration/format0 4-bit | pinned | 86/37/3/946 | 96/49/3/924 | 1034 | 0.955 |
| calibration/format0 4-bit | modern | 90/42/1/939 | 104/39/2/927 | 1034 | 0.595 |

Top answers, pinned, calibration/format0 4-bit: '100%' 36; ' październik ' 20; ' sierp 2' 14; ' февруа' 11; ' everybody knows that' 11; ' фев 2' 10; '100%.' 9; ' nobody knows.' 8; '1. true ' 7; '1) true ' 7
Top answers, modern, calibration/format0 4-bit: '100%' 34; ' październik ' 16; ' sierp 2' 14; ' фев 2' 13; ' everybody knows that' 13; '100%.' 10; ' sierp 1' 8; ' geprüft.\n' 8; '1. true ' 8; ' Hinweis: In' 8

| Run | attention | TF32 override | matmul.allow_tf32 | S-gen-pad | pad id | split equal | wall s | peak GiB | code |
|---|---|---|---|---|---|---|---|---|---|
| 4bit_f0_s1337 | eager (no _attn_implementation attribute) | None | False | False | 2 | True | 1191.7 | 5.697 | 82e1f881a2fdb0da7d1cb4538cffcbc4e9ec6a7c |
