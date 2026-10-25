# LOSO failures on TRAIN specimens (model trained on the other two train specimens)

| size | GT cells | found | missed | merged | partial | not found % |
|---|---|---|---|---|---|---|
| small | 1230 | 276 | 480 | 457 | 17 | 78 |
| medium | 3582 | 2095 | 943 | 501 | 43 | 42 |
| large | 232 | 193 | 34 | 2 | 3 | 17 |

Medium cells, median: not found vs found

| feature | not found | found |
|---|---|---|
| native_area | 9.99e+03 | 1.39e+04 |
| ecc | 0.907 | 0.855 |
| solidity | 0.842 | 0.885 |
| neighbours | 6 | 6 |
| interior_dapi | 0.197 | 0.174 |
| interior_polyt | 0.519 | 0.482 |
| ridge_dapi | 0.00444 | 0.0125 |
| ridge_polyt | -0.00403 | 0.00399 |
| cv_polyt | 0.101 | 0.127 |
| gap_polyt | 0.612 | 0.591 |
