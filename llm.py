"""Language model integration and API calls"""
import os
import traceback
import httpx
from typing import List
from models import Message
from config import model_registry


async def call_ollama_local(model_name: str, messages: List[Message], temperature: float, max_tokens: int) -> str:
    """Call Ollama local model"""
    try:
        ollama_messages = []
        for msg in messages:
            role = msg.role if msg.role in ["system", "user", "assistant"] else "user"
            ollama_messages.append({"role": role, "content": msg.content})
        
        payload = {
            "model": model_name,
            "messages": ollama_messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens
            }
        }
        
        print(f"📡 Calling Ollama: {model_name}")
        async with httpx.AsyncClient(timeout=120.0) as client:
            try:
                response = await client.post(f"{model_registry.ollama_base_url}/api/chat", json=payload)
                response.raise_for_status()
                result = response.json()
                return result["message"]["content"]
            except httpx.ConnectError:
                raise Exception("Cannot connect to Ollama server. Is Ollama running?")
            except httpx.TimeoutException:
                raise Exception(f"Ollama request timeout for model {model_name}")
            except httpx.HTTPStatusError as e:
                raise Exception(f"Ollama HTTP error {e.response.status_code}: {e.response.text}")
    except Exception as e:
        print(f"Ollama Error: {e}")
        traceback.print_exc()
        raise Exception(f"Ollama API call failed: {str(e)}")


async def call_remote_model(endpoint: str, messages: List[Message], temperature: float, max_tokens: int, provider: str = "openai") -> str:
    """Call remote model API"""
    try:
        converted_messages = []
        for msg in messages:
            role = msg.role if msg.role in ["system", "user", "assistant"] else "user"
            converted_messages.append({"role": role, "content": msg.content})

        if provider == "gemini":
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise Exception("GEMINI_API_KEY environment variable is required")

            payload = {
                "model": "gemini-flash-latest",
                "messages": converted_messages,
                "temperature": temperature,
                "max_tokens": max_tokens
            }
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}"
            }

            print(f"📡 Calling Gemini API")
            async with httpx.AsyncClient(timeout=60.0) as client:
                try:
                    response = await client.post(endpoint, json=payload, headers=headers)
                    response.raise_for_status()
                    data = response.json()
                    if "choices" in data and data["choices"]:
                        return data["choices"][0]["message"]["content"]
                    raise Exception(f"Unexpected Gemini response format: {data}")
                except httpx.ConnectError:
                    raise Exception("Cannot connect to Gemini API")
                except httpx.TimeoutException:
                    raise Exception("Gemini API request timeout")
                except httpx.HTTPStatusError as e:
                    raise Exception(f"Gemini API error {e.response.status_code}: {e.response.text}")
        
        raise Exception(f"Unsupported provider: {provider}")
    except Exception as e:
        print(f"Remote Model Error: {e}")
        traceback.print_exc()
        raise Exception(f"Remote model API call failed: {str(e)}")


async def generate_response(model_config: dict, llm_messages: List[Message], temperature: float, max_tokens: int) -> str:
    """Generate LLM response with error handling"""
    try:
        if model_config["type"] == "local":
            return await call_ollama_local(
                model_config["ollama_model"],
                llm_messages,
                temperature,
                max_tokens
            )
        else:
            return await call_remote_model(
                model_config["endpoint"],
                llm_messages,
                temperature,
                max_tokens,
                provider=model_config.get("provider", "openai")
            )
    except Exception as e:
        error_msg = f"Failed to generate response: {str(e)}"
        print(f"Generation Error: {error_msg}")
        traceback.print_exc()
        raise Exception(error_msg)
