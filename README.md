# Qwen3.8-27B real-code throughput by context length

![Qwen3.8-27B coding throughput chart](context_sweep.png)

## Result

The 7 context-length means average **144.8 tokens per second**. The fastest individual run reached **183.5 tokens per second** with a 64,000-token prompt.

At the 100k challenge point, five fresh real-code requests averaged **144.0 ± 13.0 tokens per second** and peaked at **159.6 tokens per second**. At 254k, the five-request mean was **123.5 ± 7.9 tokens per second**, with a **131.5 tokens per second** peak.

| Prompt tokens | Mean tok/s | Sample SD | Median tok/s | Max tok/s | Mean TTFT, s |
|---:|---:|---:|---:|---:|---:|
| 7,999 | 159.6 | 9.4 | 158.6 | 171.7 | 2.4 |
| 32,000 | 149.7 | 3.0 | 150.6 | 153.1 | 10.4 |
| 64,000 | 151.6 | 21.1 | 138.6 | 183.5 | 23.3 |
| 99,999 | 144.0 | 13.0 | 137.0 | 159.6 | 40.8 |
| 128,000 | 144.2 | 14.1 | 152.2 | 156.6 | 56.4 |
| 192,000 | 141.2 | 3.3 | 140.3 | 145.0 | 99.6 |
| 254,000 | 123.5 | 7.9 | 121.9 | 131.5 | 151.2 |

## What the numbers mean

- Each point contains five measured requests after one warm-up request.
- Each request sends real project source from the NInfer repository and asks the model to write a dependency analyzer.
- The corpus contains 840 C, C++, CUDA, header, CMake, and Python files at Git revision `0c94153b79d8`.
- The script sorts file paths and concatenates the files. Each context is a prefix of that corpus, and the script may cut the last file to fit the requested token count.
- Each measured completion reaches the 512-token output limit.
- Decode throughput is `(completion_tokens - 1) / decode_seconds`. It excludes prompt prefill.
- The all-context average gives each context-length mean equal weight. The peak is one observed run, not an average.

## Cache and request behavior

The structured server log matched all 35 measured requests. Every measured request reported `prefix_reuse_path=full_reset` and `prefix_cache_hit_tokens=0`. Each sample rebuilt the full prompt KV state. The benchmark did not use a cached prompt replay.

This choice makes the time-to-first-token values conservative. It does not inflate decode throughput because the decode timer starts when the first generated token arrives. During decode, the model attends to the full fitted context shown in the table.

## Tested setup

- GPU: NVIDIA GeForce RTX 5090, 32 GB
- Model: `Qwen3.8-27B-NInfer`
- Engine: NInfer, one active request
- Context limit: 262,144 tokens
- KV cache: INT8 group-64
- Speculative decoding: MTP with three draft tokens and LM-head draft
- Prefill chunk: 1,024 tokens
- Sampling: temperature 0.6, top-p 0.95, top-k 20

