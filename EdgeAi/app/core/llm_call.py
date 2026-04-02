import requests
import json
import logging
from app.core.config import cfg

logger = logging.getLogger(__name__)

# Try importing llama_cpp, but allow running without it if user chooses Ollama
try:
    from llama_cpp import Llama
except ImportError:
    Llama = None

# Global instance for llama-cpp model to avoid reloading
_llama_instance = None

# Ollama HTTP API base URL
OLLAMA_BASE_URL = "http://localhost:11434"

def get_llama_instance(model_path):
    global _llama_instance
    if _llama_instance is None and Llama:
        logger.info(f"Loading local Llama model from {model_path}...")
        try:
            _llama_instance = Llama(
                model_path=model_path,
                n_ctx=2048,
                verbose=False
            )
            logger.info("Model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load Llama model: {e}")
            return None
    return _llama_instance

def ask_llama_cpp(prompt, model_path):
    llm = get_llama_instance(model_path)
    if not llm:
        return "Error: Llama model not loaded. Check path and installation."
    
    output = llm(
        prompt, 
        max_tokens=256, 
        temperature=0.7,
        stop=["User:", "\nUser"], 
        echo=False
    )
    return output["choices"][0]["text"].strip()

def ask_ollama(prompt, model_name):
    """
    Calls Ollama via its HTTP API at localhost:11434.
    This is the recommended way to interact with Ollama programmatically.
    """
    try:
        url = f"{OLLAMA_BASE_URL}/api/generate"
        payload = {
            "model": model_name,
            "prompt": prompt,
            "stream": False,  # Get the full response at once
            "options": {
                "temperature": 0.7,
                "num_predict": 150,  # Keep responses short and fast
            }
        }
        
        logger.info(f"Calling Ollama API with model: {model_name}")
        
        response = requests.post(
            url, 
            json=payload, 
            timeout=120  # 2 minute timeout for generation
        )
        
        if response.status_code != 200:
            logger.error(f"Ollama API error: {response.status_code} - {response.text}")
            return f"Error from Ollama API: {response.status_code}"
        
        result = response.json()
        answer = result.get("response", "").strip()
        
        if not answer:
            return "No response generated. Please try again."
            
        logger.info(f"Ollama response received ({len(answer)} chars)")
        return answer
        
    except requests.exceptions.ConnectionError:
        logger.error("Cannot connect to Ollama. Make sure 'ollama serve' is running.")
        return "Error: Cannot connect to Ollama. Make sure Ollama is running (ollama serve)."
    except requests.exceptions.Timeout:
        logger.error("Ollama request timed out after 120 seconds.")
        return "Error: LLM request timed out. The prompt may be too long or the model too slow."
    except Exception as e:
        logger.error(f"Ollama execution failed: {e}")
        return f"Error calling Ollama: {e}"

def ask_llm(prompt):
    """
    Main entry point. Routes to configured provider.
    """
    # Get config with defaults
    llm_config = cfg.get("llm", {})
    provider = llm_config.get("provider", "ollama")  # default to ollama
    model_name_or_path = llm_config.get("model", "gemma3")  # default model name

    if provider == "llama-cpp":
        return ask_llama_cpp(prompt, model_path=model_name_or_path)
    elif provider == "ollama":
        return ask_ollama(prompt, model_name=model_name_or_path)
    else:
        return f"Unknown LLM provider: {provider}. Check config.yaml."
