# vLLM Inference

This folder keeps only the Python benchmarking helper:

- `vllm_inference_mm.py`

Typical server variables:

- `VLLM_HOST`: host where the OpenAI-compatible `vLLM` server is running
  - current example: `"127.0.0.1"`
- `VLLM_PORT`: port where the OpenAI-compatible `vLLM` server is listening
  - current example: `"8010"`

Example base URL:

- `http://${VLLM_HOST}:${VLLM_PORT}/v1`
  - current example: `"http://127.0.0.1:8010/v1"`

Observed DGX Spark benchmark snapshot:

- wall time: `177.62s`
- throughput: `0.5630 req/s`
- mean TTFT: `2.70s`

See the top-level README for the recommended DGX Spark `vLLM` server command.
