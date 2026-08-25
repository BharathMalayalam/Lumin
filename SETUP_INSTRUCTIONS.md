# Step-by-Step Setup Guide: Qwen3 / Qwen LLM API Integration

This guide provides instructions for setting up and running **The Copy Desk** with Qwen / Qwen3 LLM models.

---

## 📌 Prerequisites

To use Qwen models, you will need a Qwen API key from one of the following providers:
1. **Alibaba Cloud DashScope** (Official Qwen API provider)
2. **OpenRouter** (Unified API provider supporting Qwen models)
3. **SiliconFlow** or any OpenAI-compatible provider hosting Qwen models

---

## 🔑 Step 1: Obtain Your Qwen API Key

### Option A: Alibaba Cloud DashScope (Recommended)
1. Go to the [Alibaba Cloud DashScope Console](https://dashscope.console.aliyun.com/).
2. Create an account or log in.
3. Navigate to **API-KEY Management** and click **Create new API-KEY**.
4. Copy your generated API key (`sk-...`).

### Option B: OpenRouter
1. Visit [OpenRouter Keys](https://openrouter.ai/keys).
2. Generate an API Key.
3. Use Base URL: `https://openrouter.ai/api/v1`
4. Model name format: `qwen/qwen-2.5-72b-instruct`

---

## ⚙️ Step 2: Configure Environment Files

You can configure your API credentials using any of the following methods:

### Method 1: Using `.env` / `.env.example`
1. Locate `.env.example` in the project root directory.
2. Create a copy named `.env`:
   ```bash
   cp .env.example .env
   ```
3. Open `.env` and fill in your API key and preferred configuration:
   ```env
   QWEN_API_KEY=sk-your-actual-qwen-api-key
   QWEN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
   DEFAULT_QWEN_MODEL=qwen-max
   DEFAULT_PROVIDER=qwen
   ```

### Method 2: Pre-configuring `env.js` (For Direct Browser Launch)
When opening `humanizer.html` directly in a web browser without a build server, edit `env.js`:
```javascript
window.ENV = {
  QWEN_API_KEY: "sk-your-actual-qwen-api-key",
  QWEN_BASE_URL: "https://dashscope.aliyuncs.com/compatible-mode/v1",
  DEFAULT_QWEN_MODEL: "qwen-max",
  DEFAULT_PROVIDER: "qwen"
};
```

### Method 3: In-UI Control Panel
You can also enter your API Key directly into the **Qwen API Key** input field at the top of the web application. Your key is automatically saved securely in your browser's `localStorage`.

---

## 🚀 Step 3: Launch and Run the Application

1. **Do NOT open `humanizer.html` directly via double-click** — `file://` pages break browser `fetch`/CORS. Serve it over HTTP instead:
   - With Docker: start `docker compose up -d mistral-server`, then open **http://localhost:8010/**
   - Without Docker: run `python server.py`, then open **http://localhost:8010/** (or `npx serve .`)
2. In the top control bar:
   - **LLM Provider**: Select **Qwen (DashScope / OpenRouter)**.
   - **API Base URL**: Default is `https://dashscope.aliyuncs.com/compatible-mode/v1` (or your provider's URL).
   - **Qwen API Key**: Enter your key if not prefilled.
   - **Model**: Select from:
     - `qwen-max` (Highest quality flagship model)
     - `Mistral 7B Instruct v0.3 (Local Server)` (Local inference via `mistral_inference`)
     - `Mistral 7B Instruct v0.3 (OpenRouter)` (Hosted Mistral 7B)
     - `qwen2.5-72b-instruct` (Qwen 2.5 72B)
     - `qwen-qwq-32b` (Reasoning model)
3. Paste an AI-generated draft into the left input pane.
4. Click **Run the edit**.

---

## 🐳 Running AI Model in Docker (Reduces Local Storage)

Running the model in Docker offloads large model weight storage (14+ GB) to a managed Docker volume (`lumin_mistral_data`), freeing up your local workspace directory.

### Quick Start with Docker
1. **Ensure Docker Desktop is running**.
2. **Launch container server & download weights**:
   - On Git Bash / Linux / macOS:
     ```bash
     ./docker-start.sh
     ```
   - On Windows CMD / Batch:
     ```cmd
     docker-start.bat
     ```
   - On PowerShell:
     ```powershell
     .\docker-start.ps1
     ```
   - Or using standard Docker Compose commands:
     ```bash
     docker compose up -d mistral-server
     docker compose --profile setup run --rm model-downloader
     ```
3. **Reclaim Local Workspace Storage**:
   Once the Docker container initializes, you can safely delete the local `mistral_models` folder:
   ```bash
   rm -rf mistral_models
   ```
   *This saves ~14.5 GB of disk space on your local workspace drive!*

---

## 🤖 Running Mistral 7B Instruct v0.3 Locally (Host Python Option)

To run Mistral 7B directly on host Python without Docker:

1. **Download Model Snapshot**:
   ```bash
   python download_mistral.py
   ```
   This downloads model weights locally to `D:\Lumin\mistral_models\7B-Instruct-v0.3`.

2. **Start Local Inference Server**:
   ```bash
   python server.py
   ```
   This launches an OpenAI-compatible API endpoint on `http://localhost:8000/v1`.

3. Select **Mistral 7B Instruct v0.3 (Local Server)** in the web UI.

---

## 🛠️ Supported Models Overview

| Model ID | Provider | Description |
| :--- | :--- | :--- |
| `qwen-max` | DashScope | Flagship Qwen model with highest reasoning and rewriting capability |
| `mistralai/Mistral-7B-Instruct-v0.3` | Local Server / OpenRouter | Official Mistral AI 7B Instruct v0.3 model |
| `qwen-plus` | DashScope | Balanced speed and performance model |
| `qwen-turbo` | DashScope | High-speed, cost-effective model |
| `qwen2.5-72b-instruct` | DashScope / OpenRouter | Open-weights 72B parameter Qwen model |
| `qwen-qwq-32b` | DashScope / OpenRouter | Reasoning-focused Qwen model |

---

## ❓ Troubleshooting & FAQs

- **API Request Failed (401 Unauthorized)**: Verify that your Qwen API key is valid and correctly entered.
- **Local Server Offline**: Ensure `python server.py` is running if selecting Local Server option.
- **CORS Restrictions**: DashScope compatible mode supports browser fetch requests. If using a custom endpoint or OpenRouter, ensure standard header support.
- **Changing Providers**: You can switch between Qwen, Mistral, and Anthropic at any time using the UI model dropdown.
