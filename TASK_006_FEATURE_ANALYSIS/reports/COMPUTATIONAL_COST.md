# Workstation computational cost

Intel Core Ultra 7 265K; Windows; Python 3.12.13, NumPy 2.5.1, Pillow 12.3.0. Sequential native-image processing; filesystem cache state and scheduler not controlled. Loading includes file read and decode. Computation includes mask, normalization and selected representations, but excludes CSV writes, hashes and extra sensitivity checks. Repeat decode for illustrations is not timed. No Raspberry Pi benchmark or extrapolation.

| Dataset | Phase | Mean ms | Median ms | P95 ms |
| --- | --- | --- | --- | --- |
| 0 | Read + decode | 0.513 | 0.379 | 1.078 |
| 0 | Feature computation | 5.773 | 5.068 | 12.130 |
| 0 | Sum per image | 6.286 | 5.499 | 12.869 |
| 2 | Read + decode | 0.171 | 0.131 | 0.294 |
| 2 | Feature computation | 1.981 | 1.598 | 4.513 |
| 2 | Sum per image | 2.152 | 1.734 | 4.984 |
