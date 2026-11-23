
"""
ai_engine.py

AI provider communication module.

Providers:
1. Groq
2. OpenRouter
3. Google Gemini

Responsibilities:
- API configuration
- Model configuration
- Chat completion requests
- JSON response support where available
- Timeout handling
- Rate-limit handling
- Automatic retries
- Safe error handling

No log processing or security analysis happens here.
"""

import os
import time

import httpx
from dotenv import load_dotenv


load_dotenv()


# ============================================================
# CONFIGURATION
# ============================================================

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")


GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-120b"
)

OPENROUTER_MODEL = os.getenv(
    "OPENROUTER_MODEL",
    "nvidia/nemotron-3-ultra-550b-a55b:free"
)

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.8-flash"
)


# API endpoints

GROQ_URL = (
    "https://api.groq.com/openai/v1/chat/completions"
)

OPENROUTER_URL = (
    "https://openrouter.ai/api/v1/chat/completions"
)

GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
)


# Request settings

REQUEST_TIMEOUT = 120

MAX_RETRIES = 3

DEFAULT_MAX_OUTPUT_TOKENS = 4000

DEFAULT_TEMPERATURE = 0.2


# ============================================================
# CUSTOM ERRORS
# ============================================================

class AIEngineError(Exception):
    """Base AI engine exception."""


class APIConfigurationError(AIEngineError):
    """Missing or invalid API configuration."""


class APIRateLimitError(AIEngineError):
    """Provider rate limit exceeded."""


class APIRequestError(AIEngineError):
    """Provider request failed."""


# ============================================================
# PROVIDER CONFIGURATION
# ============================================================

PROVIDERS = {

    "groq": {
        "api_key": GROQ_API_KEY,
        "model": GROQ_MODEL,
        "url": GROQ_URL
    },

    "openrouter": {
        "api_key": OPENROUTER_API_KEY,
        "model": OPENROUTER_MODEL,
        "url": OPENROUTER_URL
    },

    "gemini": {
        "api_key": GEMINI_API_KEY,
        "model": GEMINI_MODEL,
        "url": GEMINI_URL
    }

}


# ============================================================
# VALIDATE PROVIDER CONFIGURATION
# ============================================================

def validate_provider(provider):

    provider = provider.lower().strip()

    if provider not in PROVIDERS:

        raise APIConfigurationError(
            f"Unsupported provider: {provider}"
        )

    configuration = PROVIDERS[provider]

    if not configuration["api_key"]:

        raise APIConfigurationError(
            f"Missing API key for {provider}. "
            f"Check your .env configuration."
        )

    if not configuration["model"]:

        raise APIConfigurationError(
            f"Missing model ID for {provider}."
        )

    return configuration


# ============================================================
# NORMALISE MESSAGES
# ============================================================

def normalize_messages(messages):

    if isinstance(messages, str):

        return [
            {
                "role": "user",
                "content": messages
            }
        ]

    if not isinstance(messages, list) or not messages:

        raise ValueError(
            "Messages must be a non-empty list or string."
        )

    allowed_roles = {
        "system",
        "user",
        "assistant"
    }

    normalized = []

    for message in messages:

        if not isinstance(message, dict):

            raise ValueError(
                "Each message must be a dictionary."
            )

        role = message.get("role")

        content = message.get("content")

        if role not in allowed_roles:

            raise ValueError(
                f"Invalid message role: {role}"
            )

        if not isinstance(content, str) or not content.strip():

            raise ValueError(
                "Message content cannot be empty."
            )

        normalized.append({
            "role": role,
            "content": content
        })

    return normalized


# ============================================================
# RETRY DELAY
# ============================================================

def get_retry_delay(response, attempt):

    retry_after = response.headers.get(
        "Retry-After"
    )

    if retry_after:

        try:
            return min(float(retry_after), 60)

        except ValueError:
            pass

    return min(2 ** attempt, 30)


# ============================================================
# HTTP REQUEST WITH RETRIES
# ============================================================

def send_request(url, headers, payload):

    last_error = None

    with httpx.Client(
        timeout=httpx.Timeout(REQUEST_TIMEOUT)
    ) as client:

        for attempt in range(MAX_RETRIES + 1):

            try:

                response = client.post(
                    url,
                    headers=headers,
                    json=payload
                )

                # Successful response
                if response.is_success:

                    try:
                        return response.json()

                    except ValueError:

                        raise APIRequestError(
                            "Provider returned invalid JSON."
                        )

                # Rate limit
                if response.status_code == 429:

                    if attempt < MAX_RETRIES:

                        delay = get_retry_delay(
                            response,
                            attempt
                        )

                        time.sleep(delay)

                        continue

                    raise APIRateLimitError(
                        "Provider rate limit exceeded. "
                        "Try again later."
                    )

                # Temporary server errors
                if response.status_code in (
                    500,
                    502,
                    503,
                    504
                ):

                    if attempt < MAX_RETRIES:

                        time.sleep(
                            get_retry_delay(
                                response,
                                attempt
                            )
                        )

                        continue

                # Permanent API errors
                if response.status_code in (
                    400,
                    401,
                    403,
                    404,
                    422
                ):

                    raise APIRequestError(
                        f"Provider rejected the request "
                        f"(HTTP {response.status_code}). "
                        "Check API key, model ID and request settings."
                    )

                raise APIRequestError(
                    f"Provider request failed "
                    f"(HTTP {response.status_code})."
                )

            except (
                APIRateLimitError,
                APIConfigurationError,
                APIRequestError
            ):

                raise

            except (
                httpx.TimeoutException,
                httpx.NetworkError
            ) as error:

                last_error = error

                if attempt < MAX_RETRIES:

                    time.sleep(
                        min(2 ** attempt, 30)
                    )

                    continue

                break

    raise APIRequestError(
        "Provider connection failed after retries. "
        "Check network connectivity and provider status."
    ) from last_error


# ============================================================
# GROQ REQUEST
# ============================================================

def call_groq(
    messages,
    model=None,
    temperature=DEFAULT_TEMPERATURE,
    max_tokens=DEFAULT_MAX_OUTPUT_TOKENS,
    json_mode=False
):

    configuration = validate_provider("groq")

    model = model or configuration["model"]

    messages = normalize_messages(messages)

    payload = {

        "model": model,

        "messages": messages,

        "temperature": temperature,

        "max_completion_tokens": max_tokens

    }

    if json_mode:

        payload["response_format"] = {
            "type": "json_object"
        }

    headers = {

        "Authorization": (
            f"Bearer {configuration['api_key']}"
        ),

        "Content-Type": "application/json"

    }

    result = send_request(
        configuration["url"],
        headers,
        payload
    )

    try:

        return result["choices"][0]["message"]["content"]

    except (KeyError, IndexError, TypeError):

        raise APIRequestError(
            "Groq returned an unexpected response."
        )


# ============================================================
# OPENROUTER REQUEST
# ============================================================

def call_openrouter(
    messages,
    model=None,
    temperature=DEFAULT_TEMPERATURE,
    max_tokens=DEFAULT_MAX_OUTPUT_TOKENS,
    json_mode=False
):

    configuration = validate_provider("openrouter")

    model = model or configuration["model"]

    messages = normalize_messages(messages)

    payload = {

        "model": model,

        "messages": messages,

        "temperature": temperature,

        "max_tokens": max_tokens

    }

    # Nemotron 3 Ultra free does not support
    # response_format JSON enforcement.
    # Request JSON through the prompt instead.

    headers = {

        "Authorization": (
            f"Bearer {configuration['api_key']}"
        ),

        "Content-Type": "application/json",

        "HTTP-Referer": "http://localhost:8501",

        "X-OpenRouter-Title": "Security Assessment Tool"

    }

    result = send_request(
        configuration["url"],
        headers,
        payload
    )

    try:

        return result["choices"][0]["message"]["content"]

    except (KeyError, IndexError, TypeError):

        raise APIRequestError(
            "OpenRouter returned an unexpected response."
        )


# ============================================================
# GEMINI REQUEST
# ============================================================

def call_gemini(
    messages,
    model=None,
    temperature=DEFAULT_TEMPERATURE,
    max_tokens=DEFAULT_MAX_OUTPUT_TOKENS,
    json_mode=False
):

    configuration = validate_provider("gemini")

    model = model or configuration["model"]

    messages = normalize_messages(messages)

    system_instruction = None

    contents = []

    for message in messages:

        if message["role"] == "system":

            system_instruction = message["content"]

            continue

        role = (
            "model"
            if message["role"] == "assistant"
            else "user"
        )

        contents.append({

            "role": role,

            "parts": [
                {
                    "text": message["content"]
                }
            ]

        })

    if not contents:

        raise ValueError(
            "Gemini requires at least one user or assistant message."
        )

    payload = {

        "contents": contents,

        "generationConfig": {

            "temperature": temperature,

            "maxOutputTokens": max_tokens

        }

    }

    if system_instruction:

        payload["systemInstruction"] = {

            "parts": [
                {
                    "text": system_instruction
                }
            ]

        }

    if json_mode:

        payload["generationConfig"]["responseMimeType"] = (
            "application/json"
        )

    url = (
        f"{configuration['url']}"
        f"{model}:generateContent"
    )

    headers = {

        "x-goog-api-key": configuration["api_key"],

        "Content-Type": "application/json"

    }

    result = send_request(
        url,
        headers,
        payload
    )

    try:

        parts = result["candidates"][0]["content"]["parts"]

        return "".join(
            part["text"]
            for part in parts
            if "text" in part
        )

    except (KeyError, IndexError, TypeError):

        raise APIRequestError(
            "Gemini returned an unexpected or empty response."
        )


# ============================================================
# COMMON MODEL INTERFACE
# ============================================================

def ask_model(
    provider,
    messages,
    model=None,
    temperature=DEFAULT_TEMPERATURE,
    max_tokens=DEFAULT_MAX_OUTPUT_TOKENS,
    json_mode=False
):

    provider = provider.lower().strip()

    if provider == "groq":

        return call_groq(
            messages,
            model,
            temperature,
            max_tokens,
            json_mode
        )

    elif provider == "openrouter":

        return call_openrouter(
            messages,
            model,
            temperature,
            max_tokens,
            json_mode
        )

    elif provider == "gemini":

        return call_gemini(
            messages,
            model,
            temperature,
            max_tokens,
            json_mode
        )

    else:

        raise APIConfigurationError(
            f"Unsupported AI provider: {provider}"
        )


# ============================================================
# PROVIDER CONNECTION CHECK
# ============================================================

def check_provider(provider):

    try:

        response = ask_model(

            provider=provider,

            messages=[
                {
                    "role": "user",
                    "content": (
                        "Reply with exactly: CONNECTION_OK"
                    )
                }
            ],

            temperature=0,

            max_tokens=30

        )

        return {

            "provider": provider,

            "status": "connected",

            "response": response.strip()

        }

    except Exception as error:

        return {

            "provider": provider,

            "status": "failed",

            "error": str(error)

        }


# ============================================================
# CHECK ALL PROVIDERS
# ============================================================

def check_all_providers():

    results = {}

    for provider in PROVIDERS:

        results[provider] = check_provider(
            provider
        )

    return results
