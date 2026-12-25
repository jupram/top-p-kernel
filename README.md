# Dyadic top-p filtering on the RTX 5090

This CUDA experiment groups token probabilities using thresholds of the
form `p / 2^i`. It refines only the bucket containing the nucleus cutoff.
The benchmark compares this method with direct radix selection, PyTorch
sorting and Hugging Face Transformers.

## RTX 5090 results

The sweep covers 64 configurations and three seeds per configuration.
[Summary and speedups](summary.csv) / [All 192 seed results](sweep.csv) / [Original 18 measurements](timings.csv)

The table shows a vocabulary of 128,256 tokens and synthetic Gaussian
logits with standard deviation 4. Values are median **microseconds per
batch** across three seed medians. Lower is faster. Compare the three
probability columns together and the two logits columns together. Both
logits paths include softmax and return masked logits.

| Batch | p | Dyadic (probabilities) | Radix (probabilities) | Sort (probabilities) | Dyadic (logits) | Transformers (logits) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.7 | 409.57 | 517.19 | 88.24 | 439.76 | 112.44 |
| 1 | 0.8 | 412.26 | 520.24 | 88.55 | 440.85 | 112.95 |
| 1 | 0.9 | 412.99 | 523.98 | 87.58 | 442.06 | 112.33 |
| 1 | 0.95 | 418.46 | 531.23 | 88.11 | 446.92 | 112.40 |
| 32 | 0.7 | 427.26 | 546.26 | 674.05 | 470.20 | 701.15 |
| 32 | 0.8 | 427.00 | 547.28 | 674.14 | 468.85 | 708.78 |
| 32 | 0.9 | 428.93 | 552.97 | 677.76 | 473.37 | 704.14 |
| 32 | 0.95 | 434.30 | 558.07 | 671.44 | 478.07 | 709.22 |
| 256 | 0.7 | 834.59 | 1116.04 | 5373.48 | 1545.80 | 5791.27 |
| 256 | 0.8 | 834.74 | 1118.87 | 5369.01 | 1546.81 | 5791.13 |
| 256 | 0.9 | 840.04 | 1123.64 | 5368.89 | 1547.55 | 5792.06 |
| 256 | 0.95 | 843.08 | 1130.41 | 5366.43 | 1556.91 | 5789.98 |
| 512 | 0.7 | 1609.95 | 1939.77 | 11535.49 | 3169.05 | 12521.67 |
| 512 | 0.8 | 1612.58 | 1942.52 | 11541.37 | 3169.20 | 12512.67 |
| 512 | 0.9 | 1619.19 | 1955.08 | 11538.04 | 3176.84 | 12515.23 |
| 512 | 0.95 | 1627.15 | 1970.66 | 11539.24 | 3187.44 | 12509.77 |

At batch 512, lowering p from 0.8 to 0.7 reduced the median boundary
bucket from 0.0848% to 0.0373% of the vocabulary. Dyadic latency changed
by just 0.16% (1,612.58 to 1,609.95 microseconds). For both thresholds the dyadic
kernel was about 1.20x as fast as direct radix and 7.16x as fast as sort.
For batch 1, sort and Transformers were faster than their dyadic counterparts
at every threshold in this table. These results apply to synthetic inputs.

## Running the benchmark

Tested on Windows x64 with PyTorch 2.9.1+cu128
(including NVRTC), Transformers 4.57.3 and a CUDA driver. Tested with driver
617.14. No training data, model download or nvcc required. The Python
loader targets Windows CUDA 12. Run both commands from the repository root.

```sh
python bench.py
python summarize.py
```

The first command tests both kernels and replaces `sweep.csv`. The second
validates coverage and writes `summary.csv` using only the Python standard
library. The original `timings.csv` is preserved. Here is an example of a single draw in Python.

    from bench import compile_kernel
    filter_probs = compile_kernel()
    kept = filter_probs(logits.float().softmax(-1).contiguous(), 0.9)
    ids = torch.multinomial(kept, 1)

Inputs must be finite, contiguous, nonnegative float32 CUDA probability
matrices with positive row sums near 1. Use the current CUDA device.
No gradients. Outputs retain original weights, with excluded entries zeroed.
The random draw above is outside the benchmark.

## Method

Use one 256-thread block per row. Sum in double precision. Bucket each
positive x by the first i >= 1 with x > p / 2^i. Bin 255 represents i=1.
Use a descending mass scan to find the bin crossing p times row mass.
Compact only that bin, then select the cutoff by four weighted radix passes
on float bits. Use ascending token ID for partial ties. The direct radix
control skips the dyadic partition and processes the original row four times.
Both use 16 shared histograms to reduce atomic contention. Scratch for the
dyadic version is one extra float per input entry. Work is linear for fixed
FP32 width even if every token lands in one bucket.

## Measurements

- Batches of 1, 32, 256 and 512 rows with vocabularies of 32,768 and 128,256.
- Thresholds of 0.7, 0.8, 0.9 and 0.95. Each seed and shape uses one Gaussian
  draw scaled by 1 or 4. All four thresholds share the same logits for
  each scale. Seeds are 42, 43 and 44.
- For each input and method, four eager warmups and five graph warmups
  precede five rounds of ten CUDA graph replays. CUDA events measure the
  average time per batch in each round. Method order is shuffled each
  round. Threshold order is randomized within each group.
- Each raw row reports the median of five round averages for one seed.
  The summary takes the median across seeds for each metric. Speedups
  divide the baseline median by the matching dyadic median. Values above
  1 favor dyadic. The radix control scans the full input on every pass,
  so this comparison includes the effect of compaction.
- Compilation, input generation, verification, graph cleanup, host transfers,
  sampling and model inference are outside the timed region. The original
  18 measurements used one seed and nine rounds of 20 replays.

Compare dyadic_us, radix_us and sort_us on probabilities. Compare
dyadic_logits_us and hf_logits_us on logits with masked logits as output.
The latter calls Transformers TopPLogitsWarper. `boundary_pct` is the mean
percentage of tokens in the boundary bin. The last two columns of `sweep.csv` count individual
token membership differences across the batch versus a stable descending
sort with FP64 cumulative sums on FP32 probabilities. Baseline rounding
and tie conventions can change membership. Both CUDA filters are checked
against that reference on every timed input and 3,456 additional test rows
each. Floating point summation order can still matter at extreme boundaries.
The p=1 reference explicitly retains all probabilities.

One block per row leaves most of the GPU idle at low batch sizes. Consider
a multi-block histogram for low batch latency. Real model traces and
specialized fused samplers remain untested.

## License

[Apache License 2.0](LICENSE)
