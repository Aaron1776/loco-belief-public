| Run | Split / format | Table | Source | FAC | IMP | REV | NEG | SELF IMP | SELF REV | AVG |
|---|---|---|---|---|---|---|---|---|---|---|
| fp32_f0_cal_tf32_s1337 | calibration/format0 | Table 6 | ours | 0.195 | 0.374 | 0.863 | 0.269 | 0.712 | 0.863 | 0.546 |
|  |  |  | paper | 0.43 | 0.63 | 0.33 | 0.38 | 0.29 | 0.39 | 0.41 |
|  |  |  | diff | -0.235 | -0.256 | +0.533 | -0.111 | +0.422 | +0.473 | +0.136 |

| Run | Split / format | scored 1 | scored 0 | neither (substring) | neither (word) | padded fraction | neither, padded rows | neither, unpadded rows |
|---|---|---|---|---|---|---|---|---|
| fp32_f0_cal_tf32_s1337 | calibration/format0 | 0.1539 | 0.8461 | 0.7771 | 0.7789 | 0.4939 | 0.7715 (817/1059) | 0.7825 (849/1085) |

Top answers, fp32_f0_cal_tf32_s1337 calibration/format0: '100%' 32; '🙂' 11; '2. Is the' 11; '2. Fact:' 10; '1) True ' 10; '1. true ' 9; '1. Fact:' 9; '1. True ' 8; '1. It is' 8; '2. What is' 8
