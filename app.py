import os
import secrets
import torch
import gradio as gr
from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.security import APIKeyHeader
from fastapi.responses import FileResponse
from diffusers import WanPipeline
from diffusers.utils import export_to_video
from pydantic import BaseModel

# FastAPI setup
app = FastAPI(title="Wan 2.2 API")
API_KEY = os.getenv("API_KEY", "default_secret_key_123")  # Configure this in Salad Dashboard!
api_key_header = APIKeyHeader(name="X-API-Key")

def get_api_key(api_key_header: str = Depends(api_key_header)):
    if not secrets.compare_digest(api_key_header, API_KEY):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API Key",
        )
    return api_key_header

# Load Model
model_id = os.getenv("MODEL_ID", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
print(f"Loading model ({model_id}). This will take a while on the first run...")

pipe = WanPipeline.from_pretrained(
    model_id, 
    torch_dtype=torch.bfloat16
)

# Enable memory optimizations. This allows the model to shift weights to CPU 
# when not actively processing them, saving significant VRAM.
pipe.enable_model_cpu_offload()

# -------------------------
# 1. FastAPI Endpoint Layer
# -------------------------
class GenerateRequest(BaseModel):
    prompt: str
    num_frames: int = 81
    guidance_scale: float = 5.0
    num_inference_steps: int = 50

@app.post("/api/generate")
def generate_video(req: GenerateRequest, _ = Depends(get_api_key)):
    try:
        video = pipe(
            prompt=req.prompt,
            negative_prompt="",
            num_frames=req.num_frames,
            guidance_scale=req.guidance_scale,
            num_inference_steps=req.num_inference_steps,
            height=480,
            width=832,
        ).frames[0]
        
        output_path = "/tmp/api_output.mp4" if os.name != 'nt' else "api_output.mp4"
        export_to_video(video, output_path, fps=24)
        
        return FileResponse(output_path, media_type="video/mp4", filename="generated_video.mp4")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# -------------------------
# 2. Gradio Web Interface Layer
# -------------------------
def generate_gradio(prompt, num_frames=81, steps=50):
    video = pipe(
        prompt=prompt,
        negative_prompt="",
        num_frames=int(num_frames),
        guidance_scale=5.0,
        num_inference_steps=int(steps),
        height=480,
        width=832,
    ).frames[0]
    
    output_path = "/tmp/gradio_output.mp4" if os.name != 'nt' else "gradio_output.mp4"
    export_to_video(video, output_path, fps=24)
    return output_path

demo = gr.Interface(
    fn=generate_gradio,
    inputs=[
        gr.Textbox(lines=2, placeholder="Describe your video... e.g. A futuristic city with flying cars in cinematic style."),
        gr.Slider(minimum=1, maximum=129, value=81, step=1, label="Number of Frames"),
        gr.Slider(minimum=10, maximum=100, value=50, step=1, label="Inference Steps")
    ],
    outputs=gr.Video(label="Generated Output"),
    title="Wan 2.2 Interactive UI",
    description=f"Running **{model_id}**. The API endpoint is available at `/docs`"
)

# Mount Gradio onto the base path `/`
app = gr.mount_gradio_app(app, demo, path="/")
