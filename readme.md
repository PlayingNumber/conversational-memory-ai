# Memory Chat Assistant (Ollama + Gemma)

A streaming command-line chat assistant built with Python and the official `ollama` SDK. It maintains multi-turn conversation history (`messages`), streams responses in real time, controls thinking/reasoning behavior (`think=False`), and reports per-turn performance metrics (TTFT, token counts, generation time, and tokens/sec).

## Features

- **Conversational Memory:** Appends user and assistant turns to `messages` so follow-up questions retain context during the session.
- **Token-by-Token Streaming:** Streams responses directly to the terminal as chunks arrive (`stream=True`).
- **Configurable Thinking Mode:** Supports toggling thinking/reasoning tokens via `think=False`.
- **Performance Telemetry:** Tracks Time To First Token (TTFT), prompt tokens, generated tokens, generation duration, and throughput (`tokens/sec`).

## Project Structure

```text
memory-chat-assistant/
├── .venv/                  # Python virtual environment (ignored by Git)
├── src/
│   └── Streaming_chat.py   # Main interactive streaming chat script
├── .gitignore
├── requirements.txt
└── README.md
```

## Prerequisites

1. **Python 3.10+** installed on Windows (PowerShell).
2. **Ollama** installed and running locally (`http://localhost:11434`).
   - Download from [ollama.com](https://ollama.com).
   - Verify the CLI installation:
     ```powershell
     ollama --version
     ```
   - If the server is not already running in the background, start it:
     ```powershell
     ollama serve
     ```

## Installing & Checking Gemma Models

Pull Gemma and verify that it is available locally before running the script:

```powershell
# Download Gemma from the Ollama registry
ollama pull gemma4

# Check all locally installed models
ollama list

# Optional: inspect model details and context/parameter defaults
ollama show gemma4
```

> **Note on `MODEL = "gemma4-32k"`:** If you use a custom model tag or Modelfile named `gemma4-32k`, confirm it appears in `ollama list` (or create it with `ollama create gemma4-32k -f Modelfile`), or update `MODEL` in `src/Streaming_chat.py` to match an installed model name such as `"gemma4"`.

## Setup & Installation

Run the following commands in PowerShell:

```powershell
# 1. Navigate to your projects folder and create the project directory
cd C:\AI\Projects
mkdir memory-chat-assistant
cd memory-chat-assistant

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\activate

# 3. Create source folder and install dependencies
mkdir src
pip install --upgrade pip
pip install ollama
```

Place your chat script at `src\Streaming_chat.py`.

## Running the Assistant

With your `.venv` activated and Ollama running:

```powershell
python .\src\Streaming_chat.py
```

- Type your message and press **Enter** to chat.
- Type `exit` to quit the session.

### Default Runtime Options

In `src/Streaming_chat.py`, generation is configured via `OPTIONS` and `ollama.chat(...)`:

| Setting | Default | Description |
| :--- | :--- | :--- |
| `temperature` | `0` | Deterministic token selection |
| `seed` | `42` | Fixed seed for reproducibility |
| `num_ctx` | `32768` | Context window size in tokens |
| `num_predict` | `512` | Maximum tokens generated per response |
| `think` | `False` | Disables reasoning/thinking token output |

## Pushing to Git

Create a `.gitignore` file in the project root so virtual environments, cache files, and secrets are not committed:

```gitignore
# Virtual environments
.venv/
venv/
env/

# Python cache & build artifacts
__pycache__/
*.py[cod]
*$py.class
*.egg-info/

# Environment & local config files
.env
.env.*
```

Initialize Git, commit your files, and push to your remote repository:

```powershell
git init
git add .
git commit -m "Initial commit: streaming memory chat assistant with Ollama and Gemma"
git branch -M main

# 1. Install and Authenticate GitHub CLI
winget install --id GitHub.cli
gh auth login
# Create a public (or --private) repo on GitHub, set origin, and push
git repo create conversational-memory-ai --public --source=. --remote=origin --push

git remote add origin https://github.com/PlayingNumber/memory-chat-assistant.git
git push -u origin main
```

## Troubleshooting

- **Connection refused / Ollama not reachable:** Make sure Ollama is running (`ollama serve` or the Ollama desktop app is open) and listening on port `11434`.
- **Model not found:** Run `ollama list` and ensure `MODEL` in `src/Streaming_chat.py` matches an installed model name exactly.
- **`think=False` unsupported:** Upgrade the Python SDK and Ollama server (`pip install -U ollama` and update Ollama), or check `ollama show <model>` to see the thinking options supported by your model.