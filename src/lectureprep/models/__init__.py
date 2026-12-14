import importlib

SHORT = {"openai": "gpt", "anthropic": "claude", "google": "gemini", "deepseek": "deepseek"}


def adapter(provider: str):
    # Each adapter exposes client() and complete(client, prompt, images, model).
    return importlib.import_module(f"lectureprep.models.{provider}")
