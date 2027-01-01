Place your quantized Gemma 4 E2B GGUF file here
(for example: gemma4-e2b-it-q4_k_m.gguf or your fine-tuned gemma4-e2b-consumer-q4_k_m.gguf).

The app automatically detects and loads the .gguf file directly in-process
using `llama-cpp-python` (no Ollama or external server required).

Optional environment variables:
  LLM_MODEL_PATH   - explicit path to a specific .gguf file
  LLM_N_CTX        - context window size (default: 4096)
  LLM_N_GPU_LAYERS - layers to offload to GPU (default: 0 for CPU)
  LLM_N_THREADS    - CPU threads to use (default: cpu_count)
