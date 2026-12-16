# MI250 benchmark rerun and v7 prefill experiment

**Keep v6.6 for submission.** With [fresh PyTorch timings](fresh.json), v6.6 passed all 16 cases and reached all 16 anchors. The pre-ranking score was 5.000. See the [full log](v66.log) and [per-case results](v66.json).

## Prefill timings in milliseconds

The table shows medians across four interleaved rounds from [times.json](times.json). Each configuration uses 32 voting rows. The last column uses eight waves per workgroup instead of four.

| Case | Br 32 | Br 64 | Br 128 | Br 128, eight waves |
|---|---:|---:|---:|---:|
| B1 | 40.8027 | 41.0171 | 41.6644 | 43.3671 |
| B2 | 36.1076 | 37.2765 | 39.1527 | 39.4920 |
| B3 | 28.2412 | 28.8965 | 30.4754 | 30.7268 |
| B4 | 24.4686 | 23.9512 | 25.0499 | 25.5585 |
| B5 | 5.1849 | 5.2100 | 5.2962 | 5.5217 |
| B6 | 4.0993 | 4.2602 | 4.5563 | 4.6660 |

Br 32 was fastest in five cases. Br 64 won only on B4. The wider variants also change the B4 kernel, so the difference cannot be attributed to row count alone. B4 outputs differed slightly but stayed within tolerance. Skip counts matched across all variants.

The [Br 128 run](br128.log) passed all six prefill cases. A [separate Br 64 check](br64-b4.log) passed B4. Both used the same new PyTorch timings as the v6.6 rerun.

## Reproduction

For the v6.6 rerun, run the following in the repository root on MI250 with the class environment activated. Use a new output filename for the baseline.

```bash
python setup.py build_ext --inplace
python test_blasst.py --save-baseline new-baseline.json --json-out rerun.json
```

For the experiment, start with a separate clean copy of the starter framework. Extract [v7-experiment.zip](v7-experiment.zip) there and copy [compare.py](compare.py) and [fresh.json](fresh.json) alongside setup.py. The archive already includes the modified sources.

```bash
python setup.py build_ext --inplace
python compare.py
ROWS=4 python test_blasst.py --cases B1,B2,B3,B4,B5,B6 --baseline-times fresh.json
ROWS=2 python test_blasst.py --cases B4 --repeats 7 --baseline-times fresh.json
```
