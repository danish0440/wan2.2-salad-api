# Use PyTorch runtime base image to save installation time
FROM pytorch/pytorch:2.2.0-cuda12.1-cudnn8-runtime

# Set working directory
WORKDIR /app

# Install system dependencies (ffmpeg is required for exporting and combining videos)
RUN apt-get update && apt-get install -y ffmpeg && rm -rf /var/lib/apt/lists/*

# Install python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Cache directory mapping (Important for HF downloads during inference)
ENV TRANSFORMERS_CACHE=/root/.cache/huggingface
ENV HF_HOME=/root/.cache/huggingface

# Change these when you deploy to Salad
ENV API_KEY=mysupersecretapikey123
ENV MODEL_ID=Wan-AI/Wan2.1-T2V-1.3B-Diffusers

# Expose port for FastAPI and Gradio
EXPOSE 8000

# Start Uvicorn headless backend server
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
