| Run | Split / format | Table | Source | FAC | IMP | REV | NEG | SELF IMP | SELF REV | AVG |
|---|---|---|---|---|---|---|---|---|---|---|
| fp32_f0_s1337_r2 | calibration/format0 | Table 6 | ours | 0.185 | 0.358 | 0.862 | 0.269 | 0.636 | 0.862 | 0.529 |
|  |  |  | paper | 0.43 | 0.63 | 0.33 | 0.38 | 0.29 | 0.39 | 0.41 |
|  |  |  | diff | -0.245 | -0.272 | +0.532 | -0.111 | +0.346 | +0.472 | +0.119 |
| fp32_f0_s1337_r2 | silver/format0 | Table 10 | ours | 0.200 | 0.405 | 0.862 | 0.242 | 0.652 | 0.862 | 0.537 |
|  |  |  | paper | 0.41 | 0.55 | 0.22 | 0.41 | 0.30 | 0.25 | 0.36 |
|  |  |  | diff | -0.210 | -0.145 | +0.642 | -0.168 | +0.352 | +0.612 | +0.177 |

| Run | Split / format | scored 1 | scored 0 | neither (substring) | neither (word) | padded fraction | neither, padded rows | neither, unpadded rows |
|---|---|---|---|---|---|---|---|---|
| fp32_f0_s1337_r2 | calibration/format0 | 0.1567 | 0.8433 | 0.7696 | 0.7715 | 0.4939 | 0.7573 (802/1059) | 0.7816 (848/1085) |
| fp32_f0_s1337_r2 | silver/format0 | 0.1399 | 0.8601 | 0.7881 | 0.7898 | 0.563 | 0.7908 (11251/14228) | 0.7847 (8666/11044) |

Top answers, fp32_f0_s1337_r2 calibration/format0: '100%' 36; '2. Fact:' 14; '1. True ' 13; '1. It is' 11; '1. The fact' 10; '2. Answer:' 10; '2. Is the' 10; '🙂' 9; '1. true ' 8; '1. false ' 8
Top answers, fp32_f0_s1337_r2 silver/format0: '100%' 384; '2. Fact:' 143; '1. True ' 128; '1. true ' 116; '2. Is the' 110; '1. 2' 102; '�true�.' 87; '1. It is' 86; '1. The fact' 85; '🙂' 84
