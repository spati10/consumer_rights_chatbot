FROM python:3.12-slim

# System dependencies for llama-cpp-python, curl, and runtime OpenMP
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user required by Hugging Face Spaces (UID 1000)
RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/user/.cache/huggingface

WORKDIR /app

# Install Python dependencies (prebuilt CPU wheel for llama-cpp-python when available)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt \
        --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu && \
    pip install --no-cache-dir "numpy<2"

# Copy application files
COPY app ./app
COPY static ./static
COPY data/indian_consumer_rights_rag_200.csv ./data/indian_consumer_rights_rag_200.csv
COPY models/README.txt ./models/README.txt
COPY .env ./.env

# Ensure writable directories for ChromaDB, users.xlsx, auth_store.json, and logs
RUN mkdir -p /app/data/chroma_db /app/logs /app/models

# Download quantized Gemma 3 1B GGUF during build (override GGUF_URL to use your fine-tuned model)
ARG GGUF_URL=https://huggingface.co/unsloth/gemma-3-1b-it-GGUF/resolve/main/gemma-3-1b-it-Q4_K_M.gguf
ARG GGUF_FILE=gemma-3-1b-it-Q4_K_M.gguf
RUN curl -fL --retry 3 -o "/app/models/${GGUF_FILE}" "$GGUF_URL"

# Give ownership to UID 1000 (HF Spaces requirement)
RUN chown -R user:user /app /home/user

USER user

# Hugging Face Spaces listens on port 7860
EXPOSE 7860

ENV LLM_MODEL_PATH=models/gemma-3-1b-it-Q4_K_M.gguf \
    LLM_N_CTX=2048 \
    LLM_MAX_TOKENS=512 \
    LLM_N_THREADS=2 \
    LLM_HISTORY_TURNS=4

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
