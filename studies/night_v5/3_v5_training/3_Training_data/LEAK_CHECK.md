# Leak check of the V5 night training data (2026-12-06 00:44)

Rule: exact = same md5; near-copy = dHash Hamming <= 10 and 64x64 NCC >= 0.90.

| Compared | train/val files | test files | exact | near-copy |
|---|---|---|---|---|
| reader crops vs T1 test crops + T2 test plate crops | 945 | 241 | 0 | 0 |
| detector photos/frames vs T2 test photos + T3 test frames | 1040 | 210 | 0 | 0 |

Reader plate numbers that are also T1 test numbers: 0

**Result: no test image and no test plate number is in the training / val data.**
