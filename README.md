# LLM Inference Optimization — Kaggle Sprint 2026

## 1. Project Overview

This project focuses on improving the inference performance of a Large Language Model (LLM) while maintaining acceptable response quality and meeting latency requirements.

The experiments were conducted using **Qwen2.5-1.5B-Instruct** on Kaggle's GPU environment with two NVIDIA T4 GPUs.

The main objective was to identify an inference configuration that could serve requests efficiently, handle concurrent users, and produce accurate answers without exceeding the required latency limit.

The project explores several inference optimization techniques, including quantization, data parallelism, prefix caching, batching, and speculative decoding.

## 2. Problem Statement

Serving an LLM involves more than generating correct answers. The system must also respond quickly and handle multiple requests efficiently.

As the number of users increases, inference can become limited by GPU memory, memory bandwidth, request scheduling, and the time required to process input prompts.

The challenge was to optimize the inference pipeline by investigating the trade-offs between:

- **Throughput:** How many output tokens the system generates per second.
- **Latency:** How long users wait for responses.
- **Memory usage:** How much GPU memory is required to serve the model.
- **Accuracy:** Whether optimization techniques preserve response quality.

The goal was to find a configuration that balances these factors under the available hardware constraints.

## 3. Solution and Experimental Approach

The project followed an experimental approach. Instead of selecting an optimization based only on assumptions, different configurations were tested and compared using the same workload and evaluation process.

### 3.1 Baseline Inference

The first step was to establish a baseline using the original Qwen2.5-1.5B-Instruct model with vLLM.

The baseline provided reference measurements for throughput, request latency, GPU memory usage, and answer quality.

These measurements were used to evaluate whether later optimizations actually improved performance.

### 3.2 Data Parallelism

Data parallelism was tested to use both available GPUs.

Instead of splitting the model across the two GPUs, data parallelism runs separate model replicas. Each replica can process different requests, allowing the system to serve more requests concurrently.

This was useful for improving request-serving capacity.

### 3.3 Batching and Chunked Prefill

The experiments investigated the effect of the maximum batched-token budget.

Batching allows multiple requests to be processed together, improving GPU utilization. However, large prompt-prefill workloads can delay ongoing token generation.

The token budget was therefore tested to understand its effect on throughput and latency.

### 3.4 Quantization

Quantization reduces the memory required to store model weights by using lower-precision representations.

The experiments included 4-bit AWQ and GPTQ model variants.

This allowed us to compare memory requirements, inference speed, and answer quality against the original model.

### 3.5 Prefix Caching

Prefix caching was enabled to reuse previously computed prompt information when requests share the same prefix.

This avoids repeating some computation and can improve efficiency when prompts have common content.

### 3.6 Speculative Decoding

Speculative decoding was investigated using a smaller draft model alongside the target model.

The draft model proposes tokens, and the target model verifies them. The purpose is to reduce the time required to generate output tokens.

Its usefulness depends on how often the target model accepts the proposed tokens and on the overhead introduced by verification.

### 3.7 Concurrency Testing

The final inference configuration was evaluated at different concurrency levels.

This helped examine how the system behaves as more requests arrive simultaneously and identify the point where additional concurrency begins to increase latency significantly.

## 4. Final Engineering Decision

The selected configuration used:

- **Inference engine:** vLLM
- **Target model:** Qwen2.5-1.5B-Instruct
- **Model format:** 4-bit GPTQ
- **Data parallelism:** 2 replicas
- **Prefix caching:** Enabled
- **Maximum batched-token budget:** 2048
- **Sampling configuration:** vLLM generation defaults

The final command was:

```bash
vllm serve Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4 \
  --port 8000 \
  --dtype half \
  --served-model-name Qwen/Qwen2.5-1.5B-Instruct \
  --enable-prefix-caching \
  --max-num-batched-tokens 2048 \
  --data-parallel-size 2 \
  --generation-config vllm
```

### Why this configuration?

GPTQ provided a smaller model representation, making it possible to run separate model replicas on the two available GPUs.

Data parallelism increased the capacity to serve concurrent requests, while prefix caching reduced repeated prompt computation.

The 2048-token budget provided a practical batching configuration to test the balance between processing prompts and generating output tokens.

The final sampling configuration was retained because it produced the strongest development-set accuracy among the tested GPTQ configurations.

## 5. Key Findings

The experiments highlighted several important observations:

1. **Quantization reduces memory requirements.** Using a 4-bit GPTQ checkpoint made the model more practical to serve with the available GPU memory.

2. **Data parallelism improves request-serving capacity.** Running two model replicas allows requests to be distributed across both GPUs.

3. **Throughput and latency must be considered together.** A configuration that generates more tokens per second is not necessarily better if its response latency becomes too high.

4. **Batching requires careful tuning.** The token budget affects how prompt processing and token generation share GPU resources.

5. **Optimization must preserve answer quality.** The fastest configuration is not automatically the best if it reduces accuracy.

6. **Speculative decoding is workload-dependent.** Its performance depends on whether the draft model can produce proposals that the target model frequently accepts.

## 6. Results

The selected GPTQ configuration with data parallelism, prefix caching, and vLLM sampling achieved the following previously recorded results:

| Metric | Result |
|---|---:|
| Output throughput | ~733.7 tokens/second |
| TTFT p99 | ~1.385 seconds |
| Development accuracy | 0.58 |
| Submission score | 24.4567 |

These figures are from the successful submission run. Actual performance can vary between Kaggle sessions because GPU availability and runtime conditions may differ.

The submission achieved a leaderboard score of **24.4567** at the time it was checked.

## 7. Tools and Technologies

- **Python** — experiment implementation and evaluation
- **Kaggle Notebooks** — GPU environment and experiment execution
- **vLLM** — LLM inference serving
- **Qwen2.5-1.5B-Instruct** — target language model
- **GPTQ and AWQ** — 4-bit quantization methods
- **NVIDIA T4 GPUs** — inference hardware
- **Pandas and Matplotlib** — result analysis and visualization

## 8. Conclusion

This project demonstrated that LLM inference performance depends on several interacting factors, including model precision, GPU usage, batching, caching, and concurrency.

The experiments showed the importance of measuring both performance and answer quality before selecting an optimization.

The final configuration used GPTQ quantization with two data-parallel replicas, prefix caching, and a 2048-token batching budget. It provided a practical balance between throughput, latency, memory usage, and development accuracy on the available hardware.

The main lesson was that successful inference optimization is not simply about making a model faster. It is about finding a configuration that performs efficiently while continuing to produce reliable answers.

## 9. Repository Contents

- `llm-inference-sprint-2026-Mekdes.ipynb` — notebook containing the experiments, measurements, comparisons, and final configuration.
- `README.md` — project overview, methodology, engineering decisions, and key findings.
