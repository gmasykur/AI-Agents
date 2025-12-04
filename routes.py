"""API routes and endpoints"""
import os
import time
import uuid
import json
import io
import asyncio
import traceback
from fastapi import HTTPException, UploadFile, File, Request
from fastapi.responses import JSONResponse, StreamingResponse
from PIL import Image
from typing import Dict, Any

from models import ChatRequest, ChatResponse, Choice, Message, MessageResponse, Usage, OCRRequest
from config import model_registry
from agents import AgenticOrchestrator, agent_registry
from tools import ImageToJSONTool
from llm import generate_response


# Session store
SESSIONS: Dict[str, list] = {}


def format_agent_response(raw_output: str, tool_result: dict) -> str:
    """Format agent response based on context"""
    if tool_result and tool_result.get("success"):
        return (
            "Berikut link PDF yang berisi gambar yang Anda berikan:\n\n"
            "__Download PDF__\n\n"
            "Silakan klik untuk mengunduh atau membukanya. "
            "Jika ada yang perlu diubah atau file tambahan, beri tahu saya!"
        )
    return raw_output


async def upload_file(file: UploadFile = File(...), request: Request = None) -> dict:
    """Upload and process files"""
    try:
        if not file:
            raise HTTPException(status_code=400, detail="No file provided")
        
        # Check file size (limit to 10MB)
        file_content = await file.read()
        if len(file_content) > 10 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="File size exceeds 10MB limit")
        
        base_url = str(request.base_url).rstrip('/') if request else "http://127.0.0.1:8000"
        
        PUBLIC_DIR = os.path.join(os.getcwd(), "public")
        os.makedirs(PUBLIC_DIR, exist_ok=True)
        
        try:
            # Try to process as image
            img = Image.open(io.BytesIO(file_content)).convert('RGB')
            base = f"{int(time.time())}-{uuid.uuid4().hex[:8]}"
            
            # Save image
            img_name = f"{base}.png"
            img_path = os.path.join(PUBLIC_DIR, img_name)
            try:
                img.save(img_path, "PNG")
                print(f"Saved image: {img_name}")
            except Exception as e:
                raise Exception(f"Failed to save image: {str(e)}")
            
            # Save PDF
            pdf_name = f"{base}.pdf"
            pdf_path = os.path.join(PUBLIC_DIR, pdf_name)
            try:
                img.save(pdf_path, "PDF")
                print(f"Saved PDF: {pdf_name}")
            except Exception as e:
                try:
                    os.remove(img_path)
                except:
                    pass
                raise Exception(f"Failed to save PDF: {str(e)}")
            
            return {
                "image_url": f"{base_url}/public/{img_name}",
                "file_download": f"{base_url}/public/{pdf_name}",
                "message": "File uploaded and processed successfully"
            }
            
        except Exception as img_error:
            print(f"Not an image or image processing failed: {img_error}")
            
            try:
                safe_filename = "".join(c for c in file.filename if c.isalnum() or c in ('.', '-', '_'))
                if not safe_filename:
                    safe_filename = "uploaded_file"
                
                filename = f"{int(time.time())}-{uuid.uuid4().hex[:8]}-{safe_filename}"
                path = os.path.join(PUBLIC_DIR, filename)
                
                with open(path, 'wb') as f:
                    f.write(file_content)
                
                print(f"Saved generic file: {filename}")
                
                return {
                    "file_download": f"{base_url}/public/{filename}",
                    "message": "File uploaded successfully"
                }
            except Exception as e:
                raise Exception(f"Failed to save file: {str(e)}")
                
    except HTTPException:
        raise
    except Exception as e:
        print(f"Upload Error: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"File upload failed: {str(e)}")


async def chat_completions(request: ChatRequest, req: Request) -> JSONResponse:
    """
    OpenAI-compatible chat completions endpoint with agentic behavior
    
    Example Request:
    {
        "model": "qwen",
        "temperature": 0.8,
        "max_tokens": 300,
        "messages": [
            {
                "role": "developer",
                "content": "Anda adalah System Warehouse Management pintar..."
            },
            {
                "role": "user",
                "content": "Hello, AI!"
            }
        ]
    }
    """
    response_content = ""
    image_url = None
    file_download = None
    tool_result = None
    timestamp = int(time.time())
    
    try:
        # Validate request
        if not request.messages or len(request.messages) == 0:
            raise HTTPException(
                status_code=400,
                detail="Messages array cannot be empty"
            )
        
        # Get base URL from request
        base_url = str(req.base_url).rstrip('/')
        print(f"Base URL: {base_url}")
        print(f"📨 Received {len(request.messages)} messages")
        
        # Agentic orchestration
        try:
            agent, tool_result = await AgenticOrchestrator.orchestrate(request.messages, base_url)
        except Exception as e:
            print(f"Orchestration Error: {e}")
            traceback.print_exc()
            raise HTTPException(
                status_code=500,
                detail=f"Agent orchestration failed: {str(e)}"
            )
        
        # Model selection
        try:
            model_name = request.model if request.model else agent.preferred_model
            print(f"📄 Using model: {model_name} for agent: {agent.name}")
            model_config = model_registry.get_model(model_name)
        except ValueError as e:
            print(f"Model Selection Error: {e}")
            raise HTTPException(
                status_code=400,
                detail=str(e)
            )
        
        # Build prompt with agent
        try:
            llm_messages = agent.build_prompt(request.messages, tool_result)
            print(f"Built prompt with {len(llm_messages)} messages")
        except Exception as e:
            print(f"Prompt Building Error: {e}")
            traceback.print_exc()
            raise HTTPException(
                status_code=500,
                detail=f"Failed to build prompt: {str(e)}"
            )
        
        # Session management
        try:
            session_id = request.session_id or str(uuid.uuid4())
            if session_id not in SESSIONS:
                SESSIONS[session_id] = []
            SESSIONS[session_id].extend([
                {"role": m.role, "content": m.content} 
                for m in request.messages
            ])
        except Exception as e:
            print(f"Session management warning: {e}")
        
        # Handle streaming
        if request.stream:
            async def event_stream():
                try:
                    content = await generate_response(
                        model_config, llm_messages, request.temperature, request.max_tokens
                    )
                    formatted = format_agent_response(content, tool_result)
                    
                    chunks = formatted.split('\n') if '\n' in formatted else [formatted]
                    for i, chunk in enumerate(chunks):
                        if chunk.strip():
                            payload = {
                                "id": f"chatcmpl-{int(time.time())}-{i}",
                                "object": "chat.completion.chunk",
                                "choices": [{
                                    "index": 0,
                                    "message": [{
                                        "role": "assistant",
                                        "content": chunk.strip()
                                    }]
                                }]
                            }
                            yield json.dumps(payload) + "\n"
                            await asyncio.sleep(0.05)
                    
                    yield json.dumps({"done": True}) + "\n"
                except Exception as e:
                    error_payload = {
                        "error": {
                            "message": str(e),
                            "type": "stream_error"
                        }
                    }
                    yield json.dumps(error_payload) + "\n"
            
            return StreamingResponse(event_stream(), media_type='application/json')
        
        # Non-streaming response
        try:
            raw_output = await generate_response(
                model_config, llm_messages, request.temperature, request.max_tokens
            )
            response_content = format_agent_response(raw_output, tool_result)
            print(f"Generated response: {len(response_content)} chars")
        except Exception as e:
            print(f"LLM Generation Error: {e}")
            traceback.print_exc()
            if tool_result and tool_result.get("error"):
                response_content = f"Maaf, terjadi error: {tool_result.get('error')}. Silakan coba lagi atau hubungi administrator."
            else:
                response_content = f"Maaf, saya mengalami kesulitan memproses permintaan Anda. Error: {str(e)}"
        
        # Save to session
        try:
            if session_id in SESSIONS:
                SESSIONS[session_id].append({
                    "role": "assistant",
                    "content": response_content
                })
        except Exception as e:
            print(f"Session save warning: {e}")
        
        # Extract URLs from tool result
        try:
            if tool_result and tool_result.get('success'):
                result = tool_result['result']
                image_url = result.get('image_url')
                file_download = result.get('file_download')
                print(f"📎 Attached files - Image: {bool(image_url)}, PDF: {bool(file_download)}")
        except Exception as e:
            print(f"File extraction warning: {e}")
        
        # Build response
        message_response = MessageResponse(
            content=response_content,
            file_download=file_download,
            image_url=image_url,
            role="assistant"
        )
        
        # Calculate tokens
        try:
            prompt_tokens = sum(len(m.content.split()) for m in request.messages)
            completion_tokens = len(response_content.split())
        except Exception as e:
            print(f"Token calculation warning: {e}")
            prompt_tokens = 0
            completion_tokens = 0
        
        # Build final response
        chat_response = ChatResponse(
            id=f"chatcmpl-{timestamp}{abs(hash(response_content)) % 10000}",
            object="chat.completion",
            created=timestamp,
            choices=[Choice(
                index=0,
                message=[message_response]
            )],
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens
            )
        )
        
        print(f"Response generated successfully")
        
        # Add model field to response
        response_dict = json.loads(chat_response.model_dump_json())
        response_dict["model"] = model_name
        
        return JSONResponse(
            status_code=200,
            content=response_dict
        )
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"Unexpected Error: {e}")
        traceback.print_exc()
        
        error_response = ChatResponse(
            id=f"chatcmpl-{timestamp}-error",
            object="chat.completion",
            created=timestamp,
            choices=[Choice(
                index=0,
                message=[MessageResponse(
                    content=f"Maaf, terjadi kesalahan internal. Silakan coba lagi. Error: {str(e)}",
                    role="assistant"
                )]
            )],
            usage=Usage(
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0
            )
        )
        
        response_dict = json.loads(error_response.model_dump_json())
        response_dict["model"] = request.model if request.model else "unknown"
        
        return JSONResponse(
            status_code=500,
            content=response_dict
        )


async def ocr_json(request: OCRRequest, req: Request) -> dict:
    """Direct OCR → JSON using an image URL only"""
    try:
        base_url = str(req.base_url).rstrip('/')

        if not request.image_url:
            raise HTTPException(
                status_code=400,
                detail="image_url is required"
            )

        result = await ImageToJSONTool.process_image_url(
            request.image_url,
            base_url
        )

        return {
            "success": True,
            "source": "url",
            "data": result
        }

    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }


async def list_agents() -> dict:
    """List all registered agent behaviors"""
    agents = agent_registry.list_agents()
    return {
        "agents": agents,
        "default_agent": agent_registry.default_agent
    }


async def set_default_agent(agent_name: str) -> dict:
    """Set default agent"""
    if agent_name not in agent_registry.agents:
        raise HTTPException(
            status_code=404,
            detail=f"Agent {agent_name} not found. Available: {list(agent_registry.agents.keys())}"
        )
    agent_registry.default_agent = agent_name
    return {"message": f"Default agent set to {agent_name}"}


async def list_models() -> dict:
    """List all registered models"""
    models_info = []
    for name, config in model_registry.models.items():
        models_info.append({
            "name": name,
            "type": config["type"],
            "config": config
        })
    return {"models": models_info}


async def add_model(request) -> dict:
    """Add new model to registry"""
    config = {"type": request.type}
    
    if request.type == "local":
        if not request.ollama_model:
            raise HTTPException(
                status_code=400,
                detail="ollama_model is required for local models"
            )
        config["ollama_model"] = request.ollama_model
    elif request.type == "remote":
        if not request.endpoint:
            raise HTTPException(
                status_code=400,
                detail="endpoint is required for remote models"
            )
        config["endpoint"] = request.endpoint
        if request.provider:
            config["provider"] = request.provider
    else:
        raise HTTPException(
            status_code=400,
            detail="type must be 'local' or 'remote'"
        )
    
    model_registry.add_model(request.name, config)
    return {
        "message": f"Model {request.name} added successfully",
        "config": config
    }


async def remove_model(model_name: str) -> dict:
    """Remove model from registry"""
    if model_name not in model_registry.models:
        raise HTTPException(
            status_code=404,
            detail=f"Model {model_name} not found"
        )
    model_registry.remove_model(model_name)
    return {"message": f"Model {model_name} removed successfully"}


async def check_ollama_models() -> dict:
    """Check available Ollama models"""
    try:
        import httpx
        async with httpx.AsyncClient(timeout=10.0) as client:
            try:
                response = await client.get(
                    f"{model_registry.ollama_base_url}/api/tags"
                )
                response.raise_for_status()
                return response.json()
            except httpx.ConnectError:
                raise HTTPException(
                    status_code=503,
                    detail=f"Cannot connect to Ollama server at {model_registry.ollama_base_url}. Is Ollama running?"
                )
            except httpx.TimeoutException:
                raise HTTPException(
                    status_code=504,
                    detail="Ollama server timeout"
                )
            except httpx.HTTPStatusError as e:
                raise HTTPException(
                    status_code=e.response.status_code,
                    detail=f"Ollama API error: {e.response.text}"
                )
    except HTTPException:
        raise
    except Exception as e:
        print(f"Ollama Check Error: {e}")
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"Failed to check Ollama models: {str(e)}"
        )


async def health_check() -> dict:
    """System health check"""
    return {
        "status": "healthy",
        "timestamp": int(time.time()),
        "models_available": len(model_registry.models),
        "agents_available": len(agent_registry.agents),
        "version": "1.0.0"
    }


async def root() -> dict:
    """API root"""
    return {
        "message": "AI Agent Warehouse Management API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }
