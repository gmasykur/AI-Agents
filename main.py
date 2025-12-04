"""Main application entry point"""
import os
from fastapi import FastAPI, UploadFile, File, Request
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from models import ChatRequest, OCRRequest
from routes import (
    upload_file, chat_completions, ocr_json,
    list_agents, set_default_agent,
    list_models, add_model, remove_model, check_ollama_models,
    health_check, root
)

# Initialize FastAPI app
app = FastAPI(
    title="AI Agent Warehouse Management API",
    description="OpenAI-Compatible API with Modular Agentic Tools, OCR, and Multi-Model Support",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Create public directory
PUBLIC_DIR = os.path.join(os.getcwd(), "public")
os.makedirs(PUBLIC_DIR, exist_ok=True)

# ============================================
# Upload Endpoint
# ============================================

@app.post("/v1/upload", tags=["File Management"])
async def upload(file: UploadFile = File(...), request: Request = None):
    """Upload and process files"""
    return await upload_file(file, request)

# ============================================
# Main Chat Completions Endpoint
# ============================================

@app.post("/v1/chat/completions", tags=["Chat Completions"])
async def chat(request: ChatRequest, req: Request):
    """OpenAI-compatible chat completions endpoint with agentic behavior"""
    return await chat_completions(request, req)

# ============================================
# OCR Endpoint
# ============================================

@app.post("/v1/ocr-json", tags=["OCR"])
async def ocr(request: OCRRequest, req: Request):
    """Direct OCR → JSON using an image URL only"""
    return await ocr_json(request, req)

# ============================================
# Agent Management Endpoints
# ============================================

@app.get("/v1/agents", tags=["Agent Management"])
async def agents():
    """List all registered agent behaviors"""
    return await list_agents()

@app.post("/v1/agents/set-default", tags=["Agent Management"])
async def agents_default(agent_name: str):
    """Set default agent"""
    return await set_default_agent(agent_name)

# ============================================
# Model Management Endpoints
# ============================================

@app.get("/v1/models", tags=["Model Management"])
async def models():
    """List all registered models"""
    return await list_models()

@app.post("/v1/models/add", tags=["Model Management"])
async def models_add(request):
    """Add new model to registry"""
    return await add_model(request)

@app.delete("/v1/models/{model_name}", tags=["Model Management"])
async def models_delete(model_name: str):
    """Remove model from registry"""
    return await remove_model(model_name)

@app.get("/v1/models/ollama/available", tags=["Model Management"])
async def models_ollama():
    """Check available Ollama models"""
    return await check_ollama_models()

# ============================================
# Health & Status
# ============================================

@app.get("/health", tags=["System"])
async def health():
    """System health check"""
    return await health_check()

@app.get("/", tags=["System"])
async def index():
    """API root"""
    return await root()

# ============================================
# Mount static files
# ============================================

app.mount("/public", StaticFiles(directory=PUBLIC_DIR), name="public")

# ============================================
# Main
# ============================================

if __name__ == "__main__":
    import uvicorn
    print("Starting AI Agent Warehouse Management API v1.0.0")
    print("Documentation: http://localhost:8000/docs")
    print("Health Check: http://localhost:8000/health")
    uvicorn.run(app, host="0.0.0.0", port=8000)
