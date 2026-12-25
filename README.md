# Dyadic top-p filtering on the RTX 5090

This CUDA experiment groups token probabilities using thresholds of the
form `p / 2^i`. It refines only the bucket containing the nucleus cutoff.
The benchmark compares this method with direct radix selection, PyTorch
sorting and Hugging Face Transformers.

## RTX 5090 results

Median microseconds per batch for a 128,256-token vocabulary, p = 0.9
and synthetic Gaussian logits with standard deviation 4. Lower is better.

| Batch | Dyadic (probabilities) | Radix (probabilities) | Sort (probabilities) | Dyadic (logits) | Transformers (logits) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 429.98 | 557.62 | 87.47 | 456.13 | 111.17 |
| 32 | 428.61 | 550.96 | 668.51 | 472.69 | 697.16 |
| 256 | 876.79 | 1157.92 | 5621.44 | 1611.07 | 6143.42 |

The dyadic kernel was faster than sorting at batches 32 and 256 in this
example. Sorting was faster for a single row. See [all 18 measurements](timings.csv)
for flatter distributions, a second vocabulary size and p = 0.95.

## Running the benchmark

Run python bench.py from this directory with Windows x64, PyTorch 2.9.1+cu128
(including NVRTC), Transformers 4.57.3 and a CUDA driver. Tested with driver
617.14. No training data, model download or nvcc required. The benchmark
replaces timings.csv. The Python loader targets Windows CUDA 12.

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

Seed 42. Synthetic independent Gaussian logits with standard deviation sigma.
Each configuration replays the same input. CUDA graphs, four eager warmups
and five graph warmups, median of nine shuffled rounds of 20 replays timed
with CUDA events. Times are microseconds per batch. No compilation, data
generation, host transfers, sampling or model inference in the timed region.

Compare dyadic_us, radix_us and sort_us on probabilities. Compare
dyadic_logits_us and hf_logits_us on logits with masked logits as output.
The latter calls Transformers TopPLogitsWarper. boundary_pct is the mean
fraction of tokens in the boundary bin. The final columns count individual
token membership differences across the batch versus a stable descending
sort with FP64 cumulative sums on FP32 probabilities. Baseline rounding
and tie conventions can change membership. Both CUDA filters are checked
against that reference on every timed input and 2688 additional test rows
each. Floating point summation order can still matter at extreme boundaries.
The p=1 reference explicitly retains all probabilities.

One block per row leaves most of the GPU idle at low batch sizes. Consider
a multi-block histogram for low batch latency. Real model traces and
specialized fused samplers remain untested.

## License

[Apache License 2.0](LICENSE)
