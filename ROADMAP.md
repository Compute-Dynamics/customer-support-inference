# Roadmap

- [x] Instrumented in-process MLX backend
- [x] Runtime Stability: single-request latency stability
- [x] Output Length Scaling: per-token compute vs fixed engine costs (replicated on AC power)
- [x] Pipelining Ablation: one-line mlx-lm patch removes the 14 ms fixed cost on max_tokens stops
- [ ] Report the pipelining finding upstream to ml-explore/mlx-lm
- [x] Input Length Scaling: prefill cost and the remaining ~11 ms of the TTFT gap
- [ ] Long-context decode: TPOT and KV cache growth from 2K to 32K tokens
- [x] Concurrency Scaling: synchronized bursts and sustained load on `mlx_lm.server`, with AIPerf cross-checks
- [ ] System telemetry (CPU/GPU load, frequency, temperature) in run metadata
- [ ] Additional backends (llama.cpp, vLLM)
