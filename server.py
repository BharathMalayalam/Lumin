import json
import os
import re
import sys
import urllib.request
import urllib.error
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path

import torch

# Force Hugging Face models and cache to store on D: drive (host default).
# setdefault keeps an externally-set value (e.g. /app/hf_cache in Docker) intact.
os.environ.setdefault("HF_HOME", "D:/Lumin/hf_cache")
os.environ.setdefault("TRANSFORMERS_CACHE", os.environ["HF_HOME"])
os.environ.setdefault("HF_DATASETS_CACHE", os.environ["HF_HOME"] + "/datasets")

PORT = int(os.getenv('PORT', 8010))
MISTRAL_SNAPSHOT_PATH = Path(__file__).parent.resolve().joinpath('mistral_models', '7B-Instruct-v0.3')

WEB_ROOT = Path(__file__).parent.resolve()
STATIC_FILES = {
    '/': 'humanizer.html',
    '/humanizer.html': 'humanizer.html',
    '/env.js': 'env.js',
}

# Helper to check if a directory has valid adapter files
def is_valid_adapter_dir(p):
    if not p or not p.exists():
        return False
    return (p / "adapter_config.json").exists() or (p / "adapter_model.safetensors").exists() or (p / "adapter_model.bin").exists()

# Auto-discover fine-tuned adapter directory recursively
def find_adapter_dir(base_dir):
    p = Path(base_dir)
    if not p.exists():
        return None
    if is_valid_adapter_dir(p):
        return p
    for adapter_file in p.glob("**/*adapter_config.json"):
        return adapter_file.parent
    return None

default_ft_dir = Path(__file__).parent.resolve().joinpath('fine_tuned_model')
found_ft_dir = find_adapter_dir(default_ft_dir) or find_adapter_dir(Path(__file__).parent.resolve().joinpath('fine_tuned_mistral'))

FINE_TUNED_PATH = found_ft_dir if found_ft_dir else default_ft_dir

# Resolve a HF repo to its cached snapshot dir so we never hit the network (offline-safe)
def resolve_cached_repo_dir(repo_id):
    cache_root = Path(os.environ.get('HF_HOME', str(Path.home() / '.cache' / 'huggingface')))
    repo_dir = cache_root / ('models--' + repo_id.replace('/', '--'))
    if not repo_dir.exists():
        return None
    snapshots_dir = repo_dir / 'snapshots'
    if not snapshots_dir.exists():
        return None
    for snap in sorted(snapshots_dir.iterdir()):
        if (snap / 'config.json').exists():
            return snap
    return None

GLOBAL_MODEL = None
GLOBAL_TOKENIZER = None

# Trim rambling output back to roughly the input length at sentence boundaries.
# The small fine-tuned model tends to keep generating long past the draft, so this
# keeps the rewrite close in size to the original instead of bloating it.
def trim_to_input_length(text, messages, ratio=1.15, min_words=20):
    user_text = ""
    for msg in messages:
        if msg.get('role') == 'user':
            user_text = msg.get('content', '')
    input_words = len(user_text.split()) if user_text else 0
    if input_words < min_words:
        return text
    out_words = len(text.split())
    if out_words <= int(input_words * ratio):
        return text
    target = int(input_words * ratio)
    sents = re.split(r'(?<=[.!?])\s+', text.strip())
    kept = []
    count = 0
    for s in sents:
        w = len(s.split())
        if count + w > target and kept:
            break
        if not re.match(r'^.*[.!?]$', s.strip()):
            continue
        kept.append(s)
        count += w
    return ' '.join(kept).strip() if kept else text

class MistralServerHandler(BaseHTTPRequestHandler):
    def _send_cors_headers(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type, Authorization')

    def do_OPTIONS(self):
        self.send_response(204)
        self._send_cors_headers()
        self.end_headers()

    def do_GET(self):
        if self.path in ['/health', '/v1/models']:
            has_fine_tuned = is_valid_adapter_dir(FINE_TUNED_PATH)
            has_base = MISTRAL_SNAPSHOT_PATH.exists() and (MISTRAL_SNAPSHOT_PATH / "config.json").exists()
            
            response_data = {
                "status": "ok",
                "model": "Lumin Humanizer (Qwen2.5-0.5B QLoRA adapter)" if has_fine_tuned else "Mistral-7B-Instruct-v0.3",
                "fine_tuned_active": has_fine_tuned,
                "fine_tuned_path": str(FINE_TUNED_PATH),
                "base_model_path": str(MISTRAL_SNAPSHOT_PATH),
                "downloaded": has_fine_tuned or has_base,
                "data": [
                    {
                        "id": "lumin/qwen2.5-0.5b-humanizer" if has_fine_tuned else "mistralai/Mistral-7B-Instruct-v0.3",
                        "object": "model",
                        "owned_by": "lumin"
                    }
                ]
            }
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(json.dumps(response_data).encode('utf-8'))
            return

        # Serve the web UI so it runs under http:// (file:// pages break fetch/CORS)
        if self.path in ['/favicon.ico', '/.well-known/appspecific/com.chrome.devtools.json']:
            self.send_response(204)
            self._send_cors_headers()
            self.end_headers()
            return

        if self.path in STATIC_FILES:
            file_path = WEB_ROOT / STATIC_FILES[self.path]
            if file_path.exists():
                content_type = 'text/javascript' if file_path.suffix == '.js' else 'text/html; charset=utf-8'
                self.send_response(200)
                self.send_header('Content-Type', content_type)
                self.send_header('Cache-Control', 'no-cache')
                self._send_cors_headers()
                self.end_headers()
                with open(file_path, 'rb') as f:
                    self.wfile.write(f.read())
                return

        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        if self.path == '/v1/chat/completions':
            content_length = int(self.headers.get('Content-Length', 0))
            post_data = self.rfile.read(content_length)
            try:
                payload = json.loads(post_data.decode('utf-8'))
            except Exception as e:
                self.send_response(400)
                self._send_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps({"error": f"Invalid JSON: {str(e)}"}).encode('utf-8'))
                return

            messages = payload.get('messages', [])
            temperature = payload.get('temperature', 0.7)
            max_tokens = payload.get('max_tokens', 1000)

            output_text, err = generate_mistral_response(messages, max_tokens, temperature)

            if err:
                self.send_response(400)
                self.send_header('Content-Type', 'application/json')
                self._send_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps({"error": {"message": err}}).encode('utf-8'))
                return

            response_payload = {
                "id": "chatcmpl-mistral-local",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "lumin/qwen2.5-0.5b-humanizer" if is_valid_adapter_dir(FINE_TUNED_PATH) else "mistralai/Mistral-7B-Instruct-v0.3",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": output_text
                        },
                        "finish_reason": "stop"
                    }
                ]
            }

            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(json.dumps(response_payload).encode('utf-8'))
        elif self.path == '/v1/proxy/chat/completions':
            # Server-side proxy for cloud LLMs: the API key stays in the server
            # environment (.env), never exposed to the browser.
            content_length = int(self.headers.get('Content-Length', 0))
            post_data = self.rfile.read(content_length)
            try:
                payload = json.loads(post_data.decode('utf-8'))
            except Exception as e:
                self.send_response(400)
                self._send_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps({"error": {"message": f"Invalid JSON: {str(e)}"}}).encode('utf-8'))
                return

            # Optional per-request key from the UI (overrides server key)
            api_key = self.headers.get('X-API-Key', '').strip() or os.environ.get('QWEN_API_KEY', '').strip()
            base_url = os.environ.get('QWEN_BASE_URL', 'https://openrouter.ai/api/v1').rstrip('/')

            if not api_key:
                self.send_response(400)
                self._send_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps({"error": {"message": "No API key configured. Add QWEN_API_KEY to the .env file."}}).encode('utf-8'))
                return

            proxy_payload = {
                "model": payload.get('model'),
                "messages": payload.get('messages', []),
                "temperature": payload.get('temperature', 0.85),
                "top_p": payload.get('top_p', 0.95),
                "max_tokens": payload.get('max_tokens', 800)
            }

            req = urllib.request.Request(
                f"{base_url}/chat/completions",
                data=json.dumps(proxy_payload).encode('utf-8'),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}"
                },
                method="POST"
            )
            try:
                with urllib.request.urlopen(req, timeout=600) as resp:
                    upstream = resp.read().decode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self._send_cors_headers()
                self.end_headers()
                self.wfile.write(upstream.encode('utf-8'))
            except urllib.error.HTTPError as e:
                upstream_err = e.read().decode('utf-8', errors='replace')
                self.send_response(e.code)
                self.send_header('Content-Type', 'application/json')
                self._send_cors_headers()
                self.end_headers()
                self.wfile.write(upstream_err.encode('utf-8'))
            except Exception as e:
                self.send_response(502)
                self.send_header('Content-Type', 'application/json')
                self._send_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps({"error": {"message": f"Proxy error: {str(e)}"}}).encode('utf-8'))
        else:
            self.send_response(404)
            self.end_headers()

def generate_mistral_response(messages, max_tokens=1000, temperature=0.7):
    global GLOBAL_MODEL, GLOBAL_TOKENIZER

    has_fine_tuned = is_valid_adapter_dir(FINE_TUNED_PATH)
    has_valid_base = MISTRAL_SNAPSHOT_PATH.exists() and (MISTRAL_SNAPSHOT_PATH / "config.json").exists()

    if not has_fine_tuned and not has_valid_base:
        return None, (
            f"Fine-tuned adapter (adapter_model.safetensors) not found in {FINE_TUNED_PATH}.\n"
            "To use Local Server: place the QLoRA adapter from D:/Lumin/fine_tuned_model at that path, "
            "or run 'python download_mistral.py' for the Mistral-7B fallback.\n"
            "Or switch LLM Provider to 'Qwen (DashScope / OpenRouter)' in the UI top dropdown for instant cloud editing!"
        )

    try:
        if has_fine_tuned:
            if GLOBAL_MODEL is None or GLOBAL_TOKENIZER is None:
                print(f"Loading fine-tuned model weights from {FINE_TUNED_PATH}...")
                from transformers import AutoModelForCausalLM, AutoTokenizer
                from peft import PeftModel
                
                # Base model used during QLoRA training
                base_model_source = resolve_cached_repo_dir("Qwen/Qwen2.5-0.5B-Instruct") or "Qwen/Qwen2.5-0.5B-Instruct"
                print(f"Loading base model '{base_model_source}'...")
                
                GLOBAL_TOKENIZER = AutoTokenizer.from_pretrained(base_model_source, trust_remote_code=True)
                
                base_model = AutoModelForCausalLM.from_pretrained(
                    base_model_source,
                    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                    device_map="auto" if torch.cuda.is_available() else "cpu",
                    trust_remote_code=True
                )
                print(f"Loading LoRA adapter weights from {FINE_TUNED_PATH}...")
                GLOBAL_MODEL = PeftModel.from_pretrained(base_model, str(FINE_TUNED_PATH))
                print("Fine-tuned model successfully loaded into memory!")
            
            prompt = ""
            for msg in messages:
                prompt += f"{msg.get('role', 'user')}: {msg.get('content', '')}\n"
            prompt += "assistant:"
            
            inputs = GLOBAL_TOKENIZER(prompt, return_tensors="pt")
            if torch.cuda.is_available():
                inputs = inputs.to("cuda")
                
            outputs = GLOBAL_MODEL.generate(**inputs, max_new_tokens=max_tokens, temperature=temperature, do_sample=True, eos_token_id=GLOBAL_TOKENIZER.eos_token_id)
            result = GLOBAL_TOKENIZER.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
            return trim_to_input_length(result.strip(), messages), None

        # Fallback to mistral_inference for native snapshot
        from mistral_inference.transformer import Transformer
        from mistral_inference.generate import generate
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
        from mistral_common.protocol.instruct.messages import UserMessage, SystemMessage
        from mistral_common.protocol.instruct.request import ChatCompletionRequest

        tokenizer = MistralTokenizer.from_file(str(MISTRAL_SNAPSHOT_PATH / "tokenizer.model.v3"))
        model = Transformer.from_folder(str(MISTRAL_SNAPSHOT_PATH))

        formatted_messages = []
        for msg in messages:
            role = msg.get('role', 'user')
            content = msg.get('content', '')
            if role == 'system':
                formatted_messages.append(SystemMessage(content=content))
            else:
                formatted_messages.append(UserMessage(content=content))

        completion_request = ChatCompletionRequest(messages=formatted_messages)
        tokens = tokenizer.encode_chat_completion(completion_request).tokens

        out_tokens, _ = generate([tokens], model, max_tokens=max_tokens, temperature=temperature, eos_id=tokenizer.instruct_tokenizer.tokenizer.eos_id)
        result = tokenizer.instruct_tokenizer.tokenizer.decode(out_tokens[0])
        return result, None
    except Exception as e:
        return None, f"Inference error: {str(e)}"

def run():
    print(f"Starting Local Inference Server on port {PORT}...")
    print(f"Fine-Tuned Adapter Path: {FINE_TUNED_PATH} (Valid Adapter: {is_valid_adapter_dir(FINE_TUNED_PATH)})")
    print(f"Base Model Path: {MISTRAL_SNAPSHOT_PATH}")
    print(f"Endpoint: http://localhost:{PORT}/v1/chat/completions")
    server = HTTPServer(('0.0.0.0', PORT), MistralServerHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
        server.server_close()

if __name__ == "__main__":
    run()
