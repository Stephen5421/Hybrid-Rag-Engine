import os
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from openai import APIError as OpenAIAPIError
from openai import OpenAI

from corpus_config import ENV_PATH, GEMINI_FALLBACK_MODELS, GROQ_MODELS


class LLMRouter:
  """Multi-provider LLM generator: FreeLLMAPI -> Groq -> Gemini with zero-sleep failover."""

  def __init__(self) -> None:
    load_dotenv(dotenv_path=ENV_PATH)

    self.freellm_url = os.getenv(
        "FREELLMAPI_BASE_URL", "http://127.0.0.1:31415/v1"
    ).strip()
    self.freellm_key = os.getenv("FREELLMAPI_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()

    has_freellm = bool(
        self.freellm_key and "paste-your-unified-key" not in self.freellm_key
    )
    has_groq = bool(groq_key and "your_actual_groq" not in groq_key)
    has_gemini = bool(gemini_key and "your_existing_gemini" not in gemini_key)

    if not (has_freellm or has_groq or has_gemini):
      raise EnvironmentError(
          f"No valid API keys found in {ENV_PATH}. Add FREELLMAPI_API_KEY,"
          " GROQ_API_KEY, or GEMINI_API_KEY."
      )

    self.freellm_client = (
        OpenAI(
            api_key=self.freellm_key, base_url=self.freellm_url, max_retries=0
        )
        if has_freellm
        else None
    )
    self.groq_client = (
        OpenAI(
            api_key=groq_key,
            base_url="https://api.groq.com/openai/v1",
            max_retries=0,
        )
        if has_groq
        else None
    )
    self.gemini_client = (
        genai.Client(api_key=gemini_key) if has_gemini else None
    )

  def generate(self, user_prompt: str, system_prompt: str) -> tuple[str, str]:
    """Route through FreeLLMAPI first, then fall back to direct Groq/Gemini."""
    last_error = None

    if self.freellm_client is not None:
      for route_profile in ["auto", "auto:smart"]:
        try:
          completion = self.freellm_client.chat.completions.create(
              model=route_profile,
              temperature=0.1,
              messages=[
                  {"role": "system", "content": system_prompt},
                  {"role": "user", "content": user_prompt},
              ],
          )
          routed_model = getattr(completion, "model", route_profile)
          return (
              completion.choices[0].message.content,
              f"FreeLLMAPI -> {routed_model}",
          )
        except Exception as err:
          print(
              f"  [!] FreeLLMAPI ({route_profile}) unavailable ({err})."
              " Switching..."
          )
          last_error = err

    if self.groq_client is not None:
      for model_name in GROQ_MODELS:
        try:
          completion = self.groq_client.chat.completions.create(
              model=model_name,
              temperature=0.1,
              messages=[
                  {"role": "system", "content": system_prompt},
                  {"role": "user", "content": user_prompt},
              ],
          )
          return (
              completion.choices[0].message.content,
              f"Groq ({model_name})",
          )
        except OpenAIAPIError as err:
          last_error = err

    if self.gemini_client is not None:
      for model_name in GEMINI_FALLBACK_MODELS:
        try:
          response = self.gemini_client.models.generate_content(
              model=model_name,
              contents=user_prompt,
              config=types.GenerateContentConfig(
                  system_instruction=system_prompt,
                  temperature=0.1,
              ),
          )
          return response.text, f"Gemini ({model_name})"
        except genai_errors.APIError as err:
          if err.code in {429, 500, 502, 503, 504}:
            last_error = err
            continue
          raise

    raise RuntimeError(f"All LLM providers failed. Last error: {last_error}")
