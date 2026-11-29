# Evaluation summary (synthetic market)

Capacity = AUM ($M) at which net IR falls to half its value at the smallest AUM.

## Y = 0.7

| Policy | IR @ min AUM | IR @ max AUM | Capacity ($M) | bootstrap p10-p90 |
|---|---|---|---|---|
| P0 naive | 1.44 | -0.98 | 3,824 | 2,257 - 5,873 |
| P1 GP (own impact) | 1.96 | 0.37 | 1,735 | 1,025 - 4,399 |
| P2 crowd-aware oracle | 2.11 | 0.98 | 12,073 | 3,487 - >20,000 |
| P3 residual RL on P2 | 2.33 | 0.98 | 6,155 | 2,182 - >20,000 |
| P4 residual RL on P1, no crowd | 2.38 | 0.66 | 2,801 | 1,596 - 7,561 |
| P5 end-to-end PPO | 0.43 | -0.15 | 331 | 135 - 634 |
| P6 learned GP parameters | 2.24 | 0.96 | 3,719 | 849 - >20,000 |

Shortfall decomposition at AUM 2,500 (bp of traded value; negative = gain):

| Policy | spread | own impact | crowd alignment | carried dislocation | turnover/day |
|---|---|---|---|---|---|
| P0 | 3.8 | 24.3 | 0.4 | 17.7 | 0.058 |
| P1 | 3.8 | 11.1 | 0.7 | 49.7 | 0.056 |
| P2 | 3.9 | 10.1 | 1.3 | 11.4 | 0.041 |
| P3 | 3.8 | 11.1 | 0.7 | 13.0 | 0.056 |
| P4 | 3.8 | 10.6 | 0.1 | 23.6 | 0.051 |
| P5 | 3.6 | 14.3 | -0.7 | 115.7 | 0.068 |
| P6 | 3.9 | 5.2 | 0.1 | 44.5 | 0.011 |

Decision rules: `{"capacity": {"P0": 3824.4495632516278, "P1": 1734.5735212366003, "P2": 12072.734528207095, "P3": 6155.121098874138, "P4": 2801.2786753736864, "P5": 331.06358445958386, "P6": 3718.9346548295125}, "P2_share_of_P3_gain": 1.5319012803171876, "rl_needed": false, "rl_gain_from_nonlinearity_only": false}`

## Y = 1.0

| Policy | IR @ min AUM | IR @ max AUM | Capacity ($M) | bootstrap p10-p90 |
|---|---|---|---|---|
| P0 naive | 1.30 | -1.79 | 2,035 | 1,320 - 3,101 |
| P1 GP (own impact) | 1.71 | -0.01 | 942 | 603 - 1,647 |
| P2 crowd-aware oracle | 2.14 | 0.92 | 7,383 | 2,067 - >20,000 |
| P3 residual RL on P2 | 2.48 | 0.89 | 2,185 | 1,120 - 8,434 |
| P4 residual RL on P1, no crowd | 2.50 | 0.50 | 1,758 | 1,066 - 3,213 |
| P5 end-to-end PPO | 0.36 | -0.61 | 221 | 107 - 389 |
| P6 learned GP parameters | 2.12 | 0.95 | 860 | 478 - >20,000 |

Shortfall decomposition at AUM 2,500 (bp of traded value; negative = gain):

| Policy | spread | own impact | crowd alignment | carried dislocation | turnover/day |
|---|---|---|---|---|---|
| P0 | 3.8 | 34.7 | 0.6 | 25.3 | 0.058 |
| P1 | 3.8 | 14.5 | 0.9 | 75.8 | 0.047 |
| P2 | 3.9 | 13.3 | 1.8 | 9.8 | 0.034 |
| P3 | 3.9 | 14.8 | 0.7 | 14.3 | 0.048 |
| P4 | 3.8 | 13.4 | -0.9 | 25.3 | 0.040 |
| P5 | 3.6 | 20.9 | -1.0 | 166.0 | 0.069 |
| P6 | 3.9 | 7.5 | 0.2 | 63.5 | 0.011 |

Decision rules: `{"capacity": {"P0": 2034.6558210482149, "P1": 942.3887113126377, "P2": 7383.165169744746, "P3": 2185.1149050504564, "P4": 1758.2059886186069, "P5": 220.68830531913645, "P6": 859.9673692236084}, "P2_share_of_P3_gain": 2.4477116913534287, "rl_needed": false, "rl_gain_from_nonlinearity_only": false}`

## Y = 1.3

| Policy | IR @ min AUM | IR @ max AUM | Capacity ($M) | bootstrap p10-p90 |
|---|---|---|---|---|
| P0 naive | 1.17 | -2.44 | 1,263 | 800 - 1,830 |
| P1 GP (own impact) | 1.46 | -0.34 | 624 | 402 - 1,001 |
| P2 crowd-aware oracle | 2.24 | 0.90 | 4,575 | 1,407 - >20,000 |
| P3 residual RL on P2 | 2.71 | 0.85 | 1,272 | 799 - 2,373 |
| P4 residual RL on P1, no crowd | 2.67 | 0.39 | 1,342 | 840 - 2,154 |
| P5 end-to-end PPO | 0.29 | -1.13 | 162 | 94 - 283 |
| P6 learned GP parameters | 2.01 | 0.95 | 436 | 317 - 851 |

Shortfall decomposition at AUM 2,500 (bp of traded value; negative = gain):

| Policy | spread | own impact | crowd alignment | carried dislocation | turnover/day |
|---|---|---|---|---|---|
| P0 | 3.8 | 45.1 | 0.8 | 32.9 | 0.058 |
| P1 | 3.8 | 17.7 | 1.0 | 102.3 | 0.042 |
| P2 | 3.9 | 16.5 | 2.1 | 5.7 | 0.030 |
| P3 | 3.9 | 18.3 | 0.6 | 13.8 | 0.043 |
| P4 | 3.9 | 16.2 | -2.6 | 21.8 | 0.034 |
| P5 | 3.6 | 27.8 | -1.3 | 216.5 | 0.071 |
| P6 | 3.9 | 9.7 | 0.3 | 82.6 | 0.011 |

Decision rules: `{"capacity": {"P0": 1263.3358090285992, "P1": 623.9771108863022, "P2": 4575.456629063577, "P3": 1271.8142502109063, "P4": 1341.7124103956337, "P5": 161.7761262901652, "P6": 436.0907625604379}, "P2_share_of_P3_gain": 2.7979036915224786, "rl_needed": false, "rl_gain_from_nonlinearity_only": false}`
