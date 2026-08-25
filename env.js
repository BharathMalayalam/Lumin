// Environment Configuration for The Copy Desk
// Configured for OpenRouter API
window.ENV = {
  // OpenRouter API Key for Qwen and DeepSeek models
  // NOTE: Do NOT hardcode a real key here — it ships to every browser that loads this page.
  // Enter your key in the UI control panel (stored in localStorage) instead.
  QWEN_API_KEY: "",

  // Base URL for OpenRouter API
  QWEN_BASE_URL: "https://openrouter.ai/api/v1",

  // Local Mistral Inference Server URL
  LOCAL_MISTRAL_URL: "http://localhost:8010/v1",

  // Default High-Accuracy Model on OpenRouter (DeepSeek V3 / Qwen Plus)
  DEFAULT_QWEN_MODEL: "deepseek/deepseek-chat",

  // Anthropic API Key (Optional)
  ANTHROPIC_API_KEY: "",

  // Default Provider: "qwen" or "anthropic"
  DEFAULT_PROVIDER: "qwen"
};
