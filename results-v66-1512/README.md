# BLASST on MI250 GCD (gfx90a)

The v6.6 run passed all 16 cases and reached all 16 speedup anchors. The pre-ranking score was 5.000. Final scores depend on the grading machine and class rankings.

All times below are milliseconds. Each run uses the same PyTorch baseline per case. Small timing differences can reflect run-to-run variation.

| Case | v6.1 | v6.3 | v6.4 | v6.5 | v6.6 | v6.6 speedup | Anchor |
|---|---:|---:|---:|---:|---:|---:|---:|
| A1 | 1.931 | 1.922 | 1.930 | 1.932 | 1.857 | 28.86x | 25x |
| A2 | 1.472 | 1.414 | 1.419 | 1.420 | 1.421 | 37.74x | 30x |
| A3 | 1.394 | 1.342 | 1.340 | 1.346 | 1.340 | 40.10x | 30x |
| A4 | 1.313 | 1.263 | 1.262 | 1.260 | 1.261 | 42.53x | 30x |
| A5 | 1.832 | 1.714 | 1.725 | 1.726 | 1.728 | 35.38x | 25x |
| A6 | 1.478 | 1.458 | 1.461 | 1.462 | 1.461 | 41.84x | 25x |
| A7 | 0.619 | 0.447 | 0.443 | 0.445 | 0.449 | 34.07x | 25x |
| A8 | 0.525 | 0.386 | 0.385 | 0.386 | 0.386 | 39.78x | 25x |
| A9 | 3.580 | 3.363 | 3.364 | 3.369 | 3.369 | 41.63x | 25x |
| A10 | 2.167 | 2.191 | 2.190 | 2.190 | 2.194 | 64.30x | 25x |
| B1 | 42.848 | 41.407 | 41.540 | 41.430 | 41.402 | 21.31x | 20x |
| B2 | 38.383 | 38.388 | 38.586 | 36.795 | 36.739 | 24.03x | 20x |
| B3 | 31.087 | 31.060 | 31.132 | 28.840 | 28.796 | 30.66x | 20x |
| B4 | 26.851 | 26.752 | 24.811 | 24.858 | 24.822 | 35.54x | 20x |
| B5 | 5.420 | 5.287 | 5.312 | 5.265 | 5.255 | 21.59x | 20x |
| B6 | 4.461 | 4.454 | 4.485 | 4.183 | 4.184 | 27.11x | 20x |

## Changes and verification

- v6.3 tuned split counts, unrolled the merge and specialized dense prefill.
- v6.4 deferred V loads for highly sparse prefill.
- v6.5 used 32x32x8 BF16 MFMA for full prefill tiles, retaining 16x16 for direct V loads and tails.
- v6.6 paired K tiles for dense decode with enough independent KV groups. Short dense contexts with G=16 use a BF16 residual correction.

[Full results](full.json) ? [Benchmark log](full.log) ? [Edge checks](edges.log) ? [Short sequences after correction](short.log)

The 257-token case in [the earlier diagnostic](tails.log) exceeded the dense error threshold before the correction. The final rerun passed all six additional lengths.

## Reproduce from the repository root

```bash
source /opt/class/etc/env.sh
python setup.py build_ext --inplace
python test_blasst.py --baseline-times results-v63-1486/baseline.json --json-out rerun.json
python sweep.py --edges-only
```
