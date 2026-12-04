# ============================================================

# 1. CREATE PROJECT FOLDER, VENV & INSTALL PACKAGES

# ============================================================

Set-Location C:\AI\Projects

mkdir conversational-memory-ai

Set-Location C:\AI\Projects\conversational-memory-ai



mkdir src

python -m venv .venv

.\.venv\Scripts\activate

pip install --upgrade pip

pip install ollama





# ============================================================

# 2. INSTALL & CHECK OLLAMA + GEMMA MODEL

# ============================================================

ollama --version

ollama pull gemma4

ollama list

ollama show gemma4





# ============================================================

# 3. CREATE .gitignore (RUN IN PROJECT ROOT)

# ============================================================

@'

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

'@ | Out-File -FilePath .gitignore -Encoding utf8





# ============================================================

# 4. CREATE GITHUB REPO VIA CLI & FIRST PUSH

# ============================================================

# Install & sign in to GitHub CLI (skip if already installed & logged in)

winget install --id GitHub.cli

gh auth login

gh auth status



# Initialize Git, stage files, commit, set main branch, create repo & push

git init

git add .

git commit -m "Initial commit: streaming memory chat assistant with Ollama and Gemma"

git branch -M main

gh repo create conversational-memory-ai --public --source=. --remote=origin --push



# Verify remote URL & open repo in browser

git remote -v

gh repo view --web





# ============================================================

# 5. FIX REMOTE URL IF 'origin' ALREADY EXISTS WITH WRONG URL

# ============================================================

# Replace <your-username> with your GitHub username

git remote set-url origin https://github.com/<your-username>/conversational-memory-ai.git

git remote -v

git push -u origin main





# ============================================================

# 6. EVERYDAY USAGE COMMANDS (RUNNING & UPDATING CODE)

# ============================================================

# Enter folder & activate virtual environment

Set-Location C:\AI\Projects\conversational-memory-ai

.\.venv\Scripts\activate



# Pull latest remote changes (if any)

git pull



# Run the chat assistant

python .\src\Streaming_chat.py



# Check modified/new files, stage, commit & push updates

git status

git add .

git commit -m "Update chat assistant or documentation"

git push



# Useful inspection commands

git log -n 5 --oneline

git branch -a