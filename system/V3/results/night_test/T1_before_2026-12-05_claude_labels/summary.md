# Night crop reading test (2026-12-05 21:17)

Set: `D:/498R/Google YT Video/Night dataset collector\training_set_v1` split **test**, 171 crops, 171 with a label.
Labels: Claude eye-check labels of the collector (provisional).

Plate exact = the whole plate text equals the label. 95 % Wilson interval in brackets. McNemar = exact paired test against V2 on the same crops.

| Crops | V2 | V3+night |
|---|---|---|
| all labelled crops | 83.04 % (142/171) [76.7-87.9] | 84.80 % (145/171) [78.7-89.4]; +3/-0, p = 0.25 |
| MAIN: checked on the sheets (not propagated) | 81.65 % (129/158) [74.9-86.9] | 83.54 % (132/158) [77.0-88.5]; +3/-0, p = 0.25 |
| cap4 (max 4 crops per car) | 85.27 % (110/129) [78.1-90.4] | 87.60 % (113/129) [80.8-92.2]; +3/-0, p = 0.25 |
| small crop (< 100 px wide) | 100.00 % (3/3) [43.8-100.0] | 100.00 % (3/3) [43.8-100.0]; +0/-0, p = 1 |
| crop >= 100 px wide | 82.74 % (139/168) [76.3-87.7] | 84.52 % (142/168) [78.3-89.2]; +3/-0, p = 0.25 |
| v05_gulshan1_mirpur12 | 97.53 % (79/81) [91.4-99.3] | 98.77 % (80/81) [93.3-99.8]; +1/-0, p = 1 |
| v07_gulshan_evening | 68.97 % (20/29) [50.8-82.7] | 72.41 % (21/29) [54.3-85.3]; +1/-0, p = 1 |
| v08_gulshan_mirpur_dohs | 70.49 % (43/61) [58.1-80.4] | 72.13 % (44/61) [59.8-81.8]; +1/-0, p = 1 |

Per car (crops checked on the sheets; a car is right when more than half of its crops are read right):

- V2: 90.57 % of 53 cars [79.7-95.9]
- V3+night: 90.57 % of 53 cars [79.7-95.9]; +0/-0, p = 1
