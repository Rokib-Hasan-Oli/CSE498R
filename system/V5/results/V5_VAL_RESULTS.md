# V5 step 4: settings chosen on validation against V4

Made 2026-12-07 08:10 by `tools/v5_val_check.py` (rules in its docstring, written before the run). Validation only: no test set was read. The proof (V5 against V2 on T1-T4) is step 5, run once.

V5 detector tested: `v5_det60_v8n_576_s1.pt`.

## A. Detection (our val 896 photos + NightLPD-BD val 60)

| Candidate | Night val found (143) | p vs V4 (night) | Day val found (770) | Extra boxes, our 896 photos | NightLPD-BD (63) | Small night plates | Eligible |
|---|---|---|---|---|---|---|---|
| V4 | 138 (96.50 %) |  | 747 (97.01 %) | 49 | 58 | 12 / 13 | yes |
| B 0.25 | 138 (96.50 %) | +2 / -2, p 1 | 740 (96.10 %) | 68 | 60 | 12 / 13 | no |
| C 0.25 | 138 (96.50 %) | +2 / -2, p 1 | 740 (96.10 %) | 65 | 60 | 12 / 13 | no |
| D576 0.25 | 139 (97.20 %) | +2 / -1, p 1 | 747 (97.01 %) | 51 | 60 | 12 / 13 | yes |
| D960 0.25 | 137 (95.80 %) | +1 / -2, p 1 | 747 (97.01 %) | 53 | 59 | 12 / 13 | yes |
| B 0.30 | 138 (96.50 %) | +2 / -2, p 1 | 738 (95.84 %) | 62 | 60 | 12 / 13 | no |
| C 0.30 | 138 (96.50 %) | +2 / -2, p 1 | 738 (95.84 %) | 60 | 60 | 12 / 13 | no |
| D576 0.30 | 139 (97.20 %) | +2 / -1, p 1 | 747 (97.01 %) | 51 | 60 | 12 / 13 | yes |
| D960 0.30 | 137 (95.80 %) | +1 / -2, p 1 | 747 (97.01 %) | 52 | 59 | 12 / 13 | yes |
| B 0.35 | 138 (96.50 %) | +2 / -2, p 1 | 737 (95.71 %) | 54 | 60 | 12 / 13 | no |
| C 0.35 | 138 (96.50 %) | +2 / -2, p 1 | 737 (95.71 %) | 52 | 60 | 12 / 13 | no |
| D576 0.35 | 139 (97.20 %) | +2 / -1, p 1 | 747 (97.01 %) | 51 | 60 | 12 / 13 | yes |
| D960 0.35 | 137 (95.80 %) | +1 / -2, p 1 | 747 (97.01 %) | 52 | 59 | 12 / 13 | yes |
| B 0.40 | 138 (96.50 %) | +2 / -2, p 1 | 736 (95.58 %) | 52 | 60 | 12 / 13 | no |
| C 0.40 | 138 (96.50 %) | +2 / -2, p 1 | 736 (95.58 %) | 51 | 60 | 12 / 13 | no |
| D576 0.40 | 139 (97.20 %) | +2 / -1, p 1 | 747 (97.01 %) | 51 | 60 | 12 / 13 | yes |
| D960 0.40 | 137 (95.80 %) | +1 / -2, p 1 | 747 (97.01 %) | 51 | 59 | 12 / 13 | yes |
| B 0.50 | 138 (96.50 %) | +2 / -2, p 1 | 733 (95.19 %) | 38 | 60 | 12 / 13 | no |
| C 0.50 | 138 (96.50 %) | +2 / -2, p 1 | 733 (95.19 %) | 37 | 60 | 12 / 13 | no |
| **D576 0.50** | 139 (97.20 %) | +2 / -1, p 1 | 747 (97.01 %) | 50 | 60 | 12 / 13 | yes |
| D960 0.50 | 137 (95.80 %) | +1 / -2, p 1 | 747 (97.01 %) | 51 | 59 | 12 / 13 | yes |

Best eligible: **D576 0.50**. Picked: **D576 0.50** (spec main, conf, zoom, conf = ('p18', 0.25, 'v5', 0.5)).

## B. Reading (each crop alone, exact text)

| Mode | Set | Crops | V4 readers | V5 readers | only V5 right | only V4 right | p |
|---|---|---|---|---|---|---|---|
| normal | night val (164) | 164 | 87.2 % | 90.85 % | 8 | 2 | 0.109 |
| normal | YouTube val (118) | 118 | 88.98 % | 94.92 % | 7 | 0 | 0.0156 |
| normal | main val night (46) | 46 | 82.61 % | 80.43 % | 1 | 2 | 1 |
| normal | day val (720) | 720 | 90.14 % | 90.0 % | 16 | 17 | 1 |
| normal | main val all (766) | 766 | 89.69 % | 89.43 % | 17 | 19 | 0.868 |
| night | night val (164) | 164 | 90.85 % | 90.85 % | 4 | 4 | 1 |
| night | YouTube val (118) | 118 | 92.37 % | 94.92 % | 4 | 1 | 0.375 |
| night | main val night (46) | 46 | 86.96 % | 80.43 % | 0 | 3 | 0.25 |

V5 takes the new readers: **yes**.

## C. Skip blurry

Threshold with the V5 readers: **641.7** (V4: 641.7). It skips 44 of 766 main val crops (35 of them read right); kept crops read right 90.03 %.
