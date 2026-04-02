import yaml
import os
from typing import Dict, Any

class ConfigLoader:
    """
    Singleton-style config loader. 
    Reads from config/config.yaml and provides a dict interface.
    """
    _instance = None
    _config: Dict[str, Any] = {}

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ConfigLoader, cls).__new__(cls)
            cls._instance._load_config()
        return cls._instance

    def _load_config(self):
        config_path = os.path.join(os.getcwd(), "config", "config.yaml")
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config file not found at {config_path}")
        
        with open(config_path, "r") as f:
            self._config = yaml.safe_load(f)

    @property
    def config(self) -> Dict[str, Any]:
        return self._config

# Global instance for easy import
cfg = ConfigLoader().config
