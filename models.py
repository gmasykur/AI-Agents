"""Pydantic models for request/response handling"""
from pydantic import BaseModel
from typing import List, Optional, Dict, Any


class Message(BaseModel):
    """Message model for conversation"""
    role: str
    content: str


class ChatRequest(BaseModel):
    """Chat completion request"""
    model: str = "qwen"  # Default model
    messages: List[Message]
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = 500
    stream: Optional[bool] = False
    session_id: Optional[str] = None


class MessageResponse(BaseModel):
    """Message response"""
    content: str = ""
    file_download: Optional[str] = None
    image_url: Optional[str] = None
    role: str = "assistant"


class Choice(BaseModel):
    """Choice in response"""
    index: int
    message: List[MessageResponse]  # Always a list


class Usage(BaseModel):
    """Token usage information"""
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatResponse(BaseModel):
    """Chat completion response"""
    id: str
    object: str
    created: int
    choices: List[Choice]
    usage: Usage


class ModelInfo(BaseModel):
    """Model information"""
    name: str
    type: str
    config: Dict[str, Any]


class AddModelRequest(BaseModel):
    """Request to add a new model"""
    name: str
    type: str
    ollama_model: Optional[str] = None
    endpoint: Optional[str] = None
    provider: Optional[str] = None


class OCRRequest(BaseModel):
    """OCR processing request"""
    image_url: str
