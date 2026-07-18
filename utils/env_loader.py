"""
utils/env_loader.py
Load environment variables from .env file
"""

import os
from pathlib import Path


def load_env():
    """Load environment variables from .env file if it exists."""
    env_path = Path(__file__).parent.parent / ".env"
    
    if not env_path.exists():
        return
    
    with open(env_path, "r") as f:
        for line in f:
            line = line.strip()
            # Skip comments and empty lines
            if not line or line.startswith("#"):
                continue
            
            # Parse KEY=VALUE
            if "=" in line:
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip()
                
                # Set environment variable if not already set
                if key and not os.environ.get(key):
                    os.environ[key] = value
