import ollama

import json
from pathlib import Path 

MODEL = "gemma4:12b" # model path already configured so it wil get from echo $env:OLLAMA_MODELS

# Model runtime options passed to Ollama on each chat request
OPTIONS = {
    "temperature": 0,      # Deterministic output (0 = greedy/most likely token)
    "seed": 42,            # Fixed seed for reproducibility
    "num_ctx": 4096,      # Context window size (in tokens)
    "num_predict": 512,   # Max tokens to generate (higher than 512 so thinking doesn't starve the final answer)
}

ollama.show(MODEL)
print(f"Ready: {MODEL}")
