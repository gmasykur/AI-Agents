"""Configuration and model registry management"""
from typing import Dict, List, Any


class ModelConfig:
    """Manages model configurations and registry"""
    
    def __init__(self):
        self.models = {
            "deepseek": {"type": "local", "ollama_model": "deepseek-coder:1.3b"},
            "qwen": {"type": "local", "ollama_model": "qwen2:1.5b"},
            "gemini": {
                "type": "remote",
                "endpoint": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
                "provider": "gemini"
            }
        }
        self.ollama_base_url = "http://localhost:11434"

    def get_model(self, model_name: str) -> Dict[str, Any]:
        """Get model configuration by name"""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found in registry. Available: {list(self.models.keys())}")
        return self.models[model_name]

    def list_models(self) -> List[str]:
        """List all available models"""
        return list(self.models.keys())

    def add_model(self, name: str, config: Dict[str, Any]):
        """Add new model to registry"""
        self.models[name] = config

    def remove_model(self, name: str):
        """Remove model from registry"""
        if name in self.models:
            del self.models[name]


# Global instance
model_registry = ModelConfig()
