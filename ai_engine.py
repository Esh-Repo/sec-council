
"""
ai_engine.py

AI provider communication module.

Providers:
1. Groq
2. OpenRouter
3. Google Gemini

Responsibilities:
- API configuration
- Provider requests
- JSON response parsing
- Safe diagnostic errors
- Token output limits
- Timeout handling
- Controlled retries

No log processing or security analysis happens here.
"""

import json
import os
import re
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
    "openai/gpt-oss-20b"
)

OPENROUTER_MODEL = os.getenv(
    "OPENROUTER_MODEL",
    "nvidia/nemotron-3-ultra-550b-a55b:free"
)

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-2.5-flash-lite"
)

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/"

REQUEST_TIMEOUT = int(os.getenv("AI_REQUEST_TIMEOUT", "60"))

# Additional attempts after the first request.
MAX_RETRIES = max(
    0,
    int(os.getenv("AI_MAX_RETRIES", "1"))
)

DEFAULT_MAX_OUTPUT_TOKENS = 1800
DEFAULT_TEMPERATURE = 0.1
MAX_ALLOWED_OUTPUT_TOKENS = 2500
MAX_RETRY_DELAY = 5

MAX_ERROR_BODY_LENGTH = 4000
MAX_RAW_RESPONSE_LENGTH = 12000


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
    """
    Provider request or response error.

    Diagnostic information:
    - provider
    - status_code
    - response_body
    - raw_response
    - details
    """

    def __init__(
        self,
        message,
        provider=None,
        status_code=None,
        response_body=None,
        raw_response=None,
        details=None
    ):
        super().__init__(message)

        self.provider = provider
        self.status_code = status_code
        self.response_body = response_body
        self.raw_response = raw_response

        self.details = dict(details or {})

        if provider:
            self.details["provider"] = provider

        if status_code is not None:
            self.details["status_code"] = status_code

        if response_body is not None:
            self.details["response_body"] = response_body

        if raw_response is not None:
            self.details["raw_response"] = raw_response


class JSONResponseError(APIRequestError):
    """Model returned a response that could not be parsed as JSON."""


# ============================================================
# PROVIDERS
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
# SAFE DIAGNOSTIC TEXT
# ============================================================

def safe_diagnostic_text(
    value,
    max_length=MAX_ERROR_BODY_LENGTH
):
    """
    Redact common credential patterns before storing diagnostics.

    This is precautionary redaction, not a guarantee that all
    possible secrets or personal information will be detected.
    """

    if value is None:
        return None

    text = str(value)

    patterns = [
        (
            r"(?i)(api[_-]?key|access[_-]?token|secret|password)"
            r"(\s*[:=]\s*)[^\s,;\"']+",
            r"\1\2[REDACTED]"
        ),
        (
            r"(?i)(authorization\s*:\s*bearer\s+)[^\s]+",
            r"\1[REDACTED]"
        ),
        (
            r"\bsk-[A-Za-z0-9_-]{12,}\b",
            "[REDACTED_KEY]"
        ),
        (
            r"\bBearer\s+[A-Za-z0-9._~+/=-]{10,}",
            "Bearer [REDACTED]"
        ),
        (
            r"(?i)(x-api-key\s*:\s*)[^\s]+",
            r"\1[REDACTED]"
        )
    ]

    for pattern, replacement in patterns:
        text = re.sub(pattern, replacement, text)

    if len(text) > max_length:
        text = text[:max_length] + "...[TRUNCATED]"

    return text


# ============================================================
# PROVIDER VALIDATION
# ============================================================

def validate_provider(provider):
    """Validate provider name, API key and model."""

    if not isinstance(provider, str):
        raise APIConfigurationError(
            "Provider must be a string."
        )

    provider = provider.lower().strip()

    if provider not in PROVIDERS:
        raise APIConfigurationError(
            f"Unsupported provider: {provider}"
        )

    configuration = PROVIDERS[provider]

    if not configuration["api_key"]:
        raise APIConfigurationError(
            f"Missing API key for {provider}. Check your .env file."
        )

    if not configuration["model"]:
        raise APIConfigurationError(
            f"Missing model ID for {provider}."
        )

    return configuration


# ============================================================
# MESSAGE VALIDATION
# ============================================================

def normalize_messages(messages):
    """Validate and normalise chat messages."""

    if isinstance(messages, str):
        messages = [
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
# OUTPUT TOKEN VALIDATION
# ============================================================

def validate_max_tokens(max_tokens):

    try:
        max_tokens = int(max_tokens)
    except (TypeError, ValueError):
        raise ValueError(
            "max_tokens must be an integer."
        )

    if max_tokens < 1:
        raise ValueError(
            "max_tokens must be greater than zero."
        )

    if max_tokens > MAX_ALLOWED_OUTPUT_TOKENS:
        raise ValueError(
            f"Output token limit cannot exceed "
            f"{MAX_ALLOWED_OUTPUT_TOKENS}."
        )

    return max_tokens


# ============================================================
# RETRY HANDLING
# ============================================================

def get_retry_delay(response, attempt):

    retry_after = response.headers.get("Retry-After")

    if retry_after:

        try:
            return min(
                max(float(retry_after), 0),
                MAX_RETRY_DELAY
            )
        except (ValueError, TypeError):
            pass

    return min(
        2 ** attempt,
        MAX_RETRY_DELAY
    )


# ============================================================
# HTTP REQUEST
# ============================================================

def send_request(
    url,
    headers,
    payload,
    provider=None
):
    """
    Send an HTTP request with controlled retries.

    Retries:
    - HTTP 429
    - HTTP 5xx
    - Network errors
    - Timeout errors

    Permanent 4xx errors are not retried.
    """

    timeout = httpx.Timeout(
        REQUEST_TIMEOUT,
        connect=10.0
    )

    last_error = None

    try:

        with httpx.Client(timeout=timeout) as client:

            for attempt in range(MAX_RETRIES + 1):

                try:

                    response = client.post(
                        url,
                        headers=headers,
                        json=payload
                    )

                    if response.is_success:

                        try:
                            result = response.json()

                        except ValueError as error:

                            raise APIRequestError(
                                f"{provider} returned invalid "
                                "HTTP JSON.",
                                provider=provider,
                                status_code=response.status_code,
                                response_body=safe_diagnostic_text(
                                    response.text
                                )
                            ) from error

                        if not isinstance(result, dict):
                            raise APIRequestError(
                                f"{provider} returned an unexpected "
                                "HTTP response format.",
                                provider=provider,
                                status_code=response.status_code,
                                response_body=safe_diagnostic_text(
                                    response.text
                                )
                            )

                        return result

                    status = response.status_code

                    error_body = safe_diagnostic_text(
                        response.text
                    )

                    # Rate limit.
                    if status == 429:

                        if attempt < MAX_RETRIES:
                            time.sleep(
                                get_retry_delay(response, attempt)
                            )
                            continue

                        raise APIRateLimitError(
                            f"{provider} rate limit exceeded "
                            "(HTTP 429).",
                            provider=provider,
                            status_code=status,
                            response_body=error_body,
                            details={
                                "retry_attempts": attempt
                            }
                        )

                    # Temporary server errors.
                    if status in (500, 502, 503, 504):

                        if attempt < MAX_RETRIES:
                            time.sleep(
                                get_retry_delay(response, attempt)
                            )
                            continue

                        raise APIRequestError(
                            f"{provider} server error "
                            f"(HTTP {status}) after retries.",
                            provider=provider,
                            status_code=status,
                            response_body=error_body,
                            details={
                                "retry_attempts": attempt
                            }
                        )

                    # Permanent client errors.
                    if 400 <= status < 500:

                        raise APIRequestError(
                            f"{provider} rejected the request "
                            f"(HTTP {status}).",
                            provider=provider,
                            status_code=status,
                            response_body=error_body,
                            details={
                                "retry_attempts": attempt
                            }
                        )

                    raise APIRequestError(
                        f"{provider} request failed "
                        f"(HTTP {status}).",
                        provider=provider,
                        status_code=status,
                        response_body=error_body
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
                            min(
                                2 ** attempt,
                                MAX_RETRY_DELAY
                            )
                        )

                        continue

                    break

    except (
        APIRateLimitError,
        APIConfigurationError,
        APIRequestError
    ):
        raise

    except httpx.HTTPError as error:
        last_error = error

    raise APIRequestError(
        f"{provider or 'Provider'} connection failed. "
        "Check your network connection and provider status.",
        provider=provider,
        details={
            "connection_error": safe_diagnostic_text(
                last_error
            ),
            "retry_attempts": MAX_RETRIES
        }
    ) from last_error


# ============================================================
# OPENAI-COMPATIBLE RESPONSE EXTRACTION
# ============================================================

def extract_chat_content(result, provider):
    """Extract text from Groq or OpenRouter responses."""

    if not isinstance(result, dict):
        raise APIRequestError(
            f"{provider} returned an invalid response object.",
            provider=provider
        )

    try:

        choices = result.get("choices", [])

        if not choices:
            raise ValueError("No choices returned.")

        message = choices[0].get("message", {})
        content = message.get("content")

        if isinstance(content, str) and content.strip():
            return content

        if isinstance(content, list):

            text_parts = []

            for item in content:

                if not isinstance(item, dict):
                    continue

                text = item.get("text")

                if isinstance(text, str):
                    text_parts.append(text)

            combined = "".join(text_parts)

            if combined.strip():
                return combined

        # Some providers may return a refusal field.
        refusal = message.get("refusal")

        if isinstance(refusal, str) and refusal.strip():
            raise APIRequestError(
                f"{provider} refused the request.",
                provider=provider,
                details={
                    "refusal": safe_diagnostic_text(refusal)
                }
            )

        finish_reason = choices[0].get("finish_reason")

        raise APIRequestError(
            f"{provider} returned an empty response.",
            provider=provider,
            details={
                "finish_reason": finish_reason,
                "usage": result.get("usage"),
                "response_structure": safe_diagnostic_text(
                    json.dumps(result, default=str)
                )
            }
        )

    except APIRequestError:
        raise

    except (KeyError, IndexError, TypeError, ValueError) as error:

        raise APIRequestError(
            f"{provider} returned an unexpected response structure.",
            provider=provider,
            details={
                "response_error": safe_diagnostic_text(error),
                "response_structure": safe_diagnostic_text(
                    json.dumps(result, default=str)
                )
            }
        ) from error


# ============================================================
# JSON RESPONSE PARSING
# ============================================================

def strip_markdown_fences(text):
    """Remove Markdown fences without damaging JSON."""

    text = text.strip()

    text = re.sub(
        r"^\s*```(?:json|javascript|js)?\s*",
        "",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(
        r"\s*```\s*$",
        "",
        text
    )

    return text.strip()


def extract_json_candidate(text):
    """
    Find the first complete JSON object or array.

    Handles nested structures, quoted braces and escaped quotes.
    """

    decoder = json.JSONDecoder()

    for index, character in enumerate(text):

        if character not in "{[":
            continue

        try:
            value, end = decoder.raw_decode(text[index:])

            if isinstance(value, (dict, list)):
                return text[index:index + end]

        except json.JSONDecodeError:
            continue

    return None


def parse_json_response(
    raw_response,
    provider="unknown"
):
    """
    Parse a model response.

    Supports:
    - Standard JSON
    - Markdown fenced JSON
    - JSON surrounded by explanatory text

    Raises JSONResponseError with bounded diagnostic details
    if parsing fails.
    """

    provider = str(provider).lower()

    if (
        not isinstance(raw_response, str)
        or not raw_response.strip()
    ):

        raise JSONResponseError(
            f"{provider} returned an empty response.",
            provider=provider,
            details={
                "parsing_error": "Empty model response."
            }
        )

    cleaned = strip_markdown_fences(raw_response)

    # First: complete response is valid JSON.
    try:

        result = json.loads(cleaned)

        if isinstance(result, (dict, list)):
            return result

    except json.JSONDecodeError:
        pass

    # Second: JSON is embedded in explanatory text.
    candidate = extract_json_candidate(cleaned)

    if candidate:

        try:

            result = json.loads(candidate)

            if isinstance(result, (dict, list)):
                return result

        except json.JSONDecodeError:
            pass

    safe_raw = safe_diagnostic_text(
        raw_response,
        max_length=MAX_RAW_RESPONSE_LENGTH
    )

    raise JSONResponseError(
        f"{provider} did not return valid JSON.",
        provider=provider,
        raw_response=safe_raw,
        details={
            "parsing_error": (
                "No complete valid JSON object or array was found."
            ),
            "raw_response": safe_raw,
            "response_length": len(raw_response)
        }
    )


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
    max_tokens = validate_max_tokens(max_tokens)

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
        "Authorization": f"Bearer {configuration['api_key']}",
        "Content-Type": "application/json"
    }

    result = send_request(
        configuration["url"],
        headers,
        payload,
        provider="groq"
    )

    return extract_chat_content(
        result,
        "Groq"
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
    max_tokens = validate_max_tokens(max_tokens)

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    # Request structured JSON when supported by the selected model.
    if json_mode:

        payload["response_format"] = {
            "type": "json_object"
        }

    headers = {
        "Authorization": f"Bearer {configuration['api_key']}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:8501",
        "X-OpenRouter-Title": "Security Assessment Tool"
    }

    result = send_request(
        configuration["url"],
        headers,
        payload,
        provider="openrouter"
    )

    return extract_chat_content(
        result,
        "OpenRouter"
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
    max_tokens = validate_max_tokens(max_tokens)

    system_instruction = None
    contents = []

    for message in messages:

        if message["role"] == "system":

            if system_instruction is None:
                system_instruction = message["content"]
            else:
                system_instruction += "\n\n" + message["content"]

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

    generation_config = {
        "temperature": temperature,
        "maxOutputTokens": max_tokens
    }

    if json_mode:

        generation_config["responseMimeType"] = "application/json"

    payload = {
        "contents": contents,
        "generationConfig": generation_config
    }

    if system_instruction:

        payload["systemInstruction"] = {
            "parts": [
                {
                    "text": system_instruction
                }
            ]
        }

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
        payload,
        provider="gemini"
    )

    candidates = result.get("candidates", [])

    if not candidates:

        raise APIRequestError(
            "Gemini returned no candidates. "
            "The request may have been blocked or rejected.",
            provider="gemini",
            details={
                "prompt_feedback": result.get("promptFeedback"),
                "response_structure": safe_diagnostic_text(
                    json.dumps(result, default=str)
                )
            }
        )

    candidate = candidates[0]

    finish_reason = candidate.get("finishReason")

    try:

        parts = candidate["content"]["parts"]

        text_parts = [
            part["text"]
            for part in parts
            if isinstance(part, dict)
            and isinstance(part.get("text"), str)
        ]

        content = "".join(text_parts)

        if not content.strip():

            raise APIRequestError(
                "Gemini returned an empty response.",
                provider="gemini",
                details={
                    "finish_reason": finish_reason
                }
            )

        # MAX_TOKENS can mean the JSON output was truncated.
        if finish_reason == "MAX_TOKENS":

            raise APIRequestError(
                "Gemini stopped because the output token limit "
                "was reached. Increase the output limit or reduce "
                "the requested response size.",
                provider="gemini",
                details={
                    "finish_reason": finish_reason,
                    "partial_response": safe_diagnostic_text(
                        content,
                        max_length=MAX_RAW_RESPONSE_LENGTH
                    )
                }
            )

        if finish_reason == "SAFETY":

            raise APIRequestError(
                "Gemini blocked the response for safety reasons.",
                provider="gemini",
                details={
                    "finish_reason": finish_reason,
                    "safety_ratings": candidate.get("safetyRatings")
                }
            )

        return content

    except APIRequestError:
        raise

    except (KeyError, IndexError, TypeError) as error:

        raise APIRequestError(
            "Gemini returned an unexpected response structure.",
            provider="gemini",
            details={
                "finish_reason": finish_reason,
                "response_structure": safe_diagnostic_text(
                    json.dumps(result, default=str)
                )
            }
        ) from error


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
    """
    Common interface used by analyzer.py.

    Returns model response text.
    """

    if not isinstance(provider, str):

        raise APIConfigurationError(
            "Provider must be a string."
        )

    provider = provider.lower().strip()

    if provider == "groq":

        return call_groq(
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode
        )

    if provider == "openrouter":

        return call_openrouter(
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode
        )

    if provider == "gemini":

        return call_gemini(
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode
        )

    raise APIConfigurationError(
        f"Unsupported AI provider: {provider}"
    )


# ============================================================
# PROVIDER CONFIGURATION CHECK
# ============================================================

def check_provider(provider):
    """Check local configuration without making an API request."""

    try:

        configuration = validate_provider(provider)

        return {
            "provider": provider,
            "status": "configured",
            "model": configuration["model"]
        }

    except AIEngineError as error:

        return {
            "provider": provider,
            "status": "failed",
            "error": str(error)
        }


def check_all_providers():
    """Check all provider configurations without contacting APIs."""

    return {
        provider: check_provider(provider)
        for provider in PROVIDERS
    }
