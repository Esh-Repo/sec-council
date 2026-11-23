
"""
data_processor.py

Local security-log preprocessing module.

Responsibilities:
- Sensitive information detection and redaction
- Consistent HMAC pseudonymisation
- Procmon CSV normalisation
- Wireshark CSV normalisation
- Relative timestamp conversion
- Duplicate removal
- Token estimation
- Token-aware chunking
- Final privacy validation

No external API calls are made by this module.
"""

import os
import re
import hmac
import hashlib
import ipaddress
import shlex

from pathlib import PureWindowsPath, PurePosixPath

import pandas as pd

from dotenv import load_dotenv
from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.nlp_engine import NlpEngineProvider

import tiktoken


load_dotenv()


# ============================================================
# CONFIGURATION
# ============================================================

PSEUDONYM_KEY = os.getenv("DATA_PSEUDONYM_KEY")

MAX_CHUNK_TOKENS = 6000
MAX_CHUNK_ROWS = 500

TOKEN_ENCODING = "cl100k_base"

if not PSEUDONYM_KEY or len(PSEUDONYM_KEY) < 32:
    raise RuntimeError(
        "DATA_PSEUDONYM_KEY must be configured "
        "with a secret of at least 32 characters."
    )


# ============================================================
# EXPECTED CSV COLUMNS
# ============================================================

WIRESHARK_COLUMNS = [
    "Packet Number",
    "Timestamp",
    "Source",
    "Destination",
    "Source Port",
    "Destination Port",
    "Protocol",
    "DNS Query",
    "TLS SNI",
    "HTTP Host"
]

PROCMON_COLUMNS = [
    "Time of Day",
    "Process Name",
    "PID",
    "Operation",
    "Path",
    "Result",
    "Detail",
    "TID",
    "Image Path",
    "Command Line",
    "Description"
]


# ============================================================
# PRESIDIO INITIALISATION
# ============================================================

def create_analyzer():

    configuration = {
        "nlp_engine_name": "spacy",
        "models": [
            {
                "lang_code": "en",
                "model_name": "en_core_web_sm"
            }
        ]
    }

    provider = NlpEngineProvider(
        nlp_configuration=configuration
    )

    nlp_engine = provider.create_engine()

    return AnalyzerEngine(
        nlp_engine=nlp_engine,
        supported_languages=["en"]
    )


ANALYZER = create_analyzer()


# ============================================================
# TOKENIZER
# ============================================================

try:
    TOKENIZER = tiktoken.get_encoding(TOKEN_ENCODING)
except Exception:
    TOKENIZER = None


def estimate_tokens(data):

    text = (
        data.to_csv(index=False)
        if isinstance(data, pd.DataFrame)
        else str(data)
    )

    if TOKENIZER:
        return len(TOKENIZER.encode(text))

    # Conservative fallback estimate
    return max(1, len(text) // 3)


# ============================================================
# CONSISTENT PSEUDONYMISATION
# ============================================================

def pseudonymize(value, category):

    if pd.isna(value) or not str(value).strip():
        return value

    value = str(value).strip()

    digest = hmac.new(
        PSEUDONYM_KEY.encode("utf-8"),
        f"{category}:{value.lower()}".encode("utf-8"),
        hashlib.sha256
    ).hexdigest()[:12]

    return f"{category}_{digest.upper()}"


# ============================================================
# IP ADDRESS SANITISATION
# ============================================================

IP_PATTERN = re.compile(
    r"(?<![a-zA-Z0-9])"
    r"(?:\d{1,3}\.){3}\d{1,3}"
    r"(?![a-zA-Z0-9])"
)


def sanitize_ip(value):

    if pd.isna(value) or not str(value).strip():
        return value

    value = str(value).strip()

    try:
        address = ipaddress.ip_address(value)

        category = (
            "PRIVATE_IP"
            if address.is_private
            else "PUBLIC_IP"
        )

        return pseudonymize(value, category)

    except ValueError:
        return sanitize_domain(value)


# ============================================================
# DOMAIN SANITISATION
# ============================================================

def sanitize_domain(value):

    if pd.isna(value) or not str(value).strip():
        return value

    value = str(value).strip().lower()

    # Separate a hostname from an optional port
    host = value.split(":")[0].rstrip(".")

    if not host:
        return value

    return pseudonymize(host, "DOMAIN")


# ============================================================
# PATH SANITISATION
# ============================================================

def sanitize_path(value):

    if pd.isna(value) or not str(value).strip():
        return value

    value = str(value).strip()

    # Preserve file extension for security analysis
    filename = re.split(r"[\\/]", value)[-1]

    extension = ""

    if "." in filename:
        extension = "." + filename.rsplit(".", 1)[-1][:12]

    return pseudonymize(value, "PATH") + extension


# ============================================================
# PROCESS NAME SANITISATION
# ============================================================

SAFE_SYSTEM_PROCESSES = {
    "system",
    "registry",
    "smss.exe",
    "csrss.exe",
    "wininit.exe",
    "services.exe",
    "lsass.exe",
    "svchost.exe",
    "explorer.exe",
    "winlogon.exe",
    "taskhostw.exe",
    "conhost.exe",
    "dwm.exe",
    "spoolsv.exe",
    "runtimebroker.exe"
}


def sanitize_process(value):

    if pd.isna(value) or not str(value).strip():
        return value

    value = str(value).strip()

    if value.lower() in SAFE_SYSTEM_PROCESSES:
        return value

    extension = ""

    if "." in value:
        extension = "." + value.rsplit(".", 1)[-1][:12]

    return pseudonymize(value, "PROCESS") + extension


# ============================================================
# COMMAND LINE SANITISATION
# ============================================================

def sanitize_command_line(value):

    if pd.isna(value) or not str(value).strip():
        return value

    value = str(value).strip()

    # Remove common credentials and secrets
    value = re.sub(
        r'(?i)(password|passwd|pwd|token|api[_-]?key|'
        r'secret|client_secret|authorization|cookie)'
        r'(\s*[=:]\s*)("[^"]*"|\'[^\']*\'|\S+)',
        r'\1\2[REDACTED]',
        value
    )

    value = re.sub(
        r"(?i)\bBearer\s+\S+",
        "Bearer [REDACTED]",
        value
    )

    try:
        arguments = shlex.split(value, posix=False)
    except ValueError:
        return "[COMMAND_LINE_REDACTED]"

    if not arguments:
        return "[COMMAND_LINE_REDACTED]"

    # Preserve executable basename, not its full path
    executable = re.split(
        r"[\\/]",
        arguments[0].strip('"')
    )[-1]

    executable = sanitize_process(executable)

    cleaned_arguments = []

    for argument in arguments[1:]:

        argument = argument.strip('"').strip("'")

        if not argument:
            continue

        # Preserve option names but redact supplied values
        if argument.startswith("--") and "=" in argument:

            option = argument.split("=", 1)[0]

            cleaned_arguments.append(
                option + "=[REDACTED]"
            )

        elif argument.startswith("-"):

            cleaned_arguments.append(argument)

        elif argument.startswith("/") and len(argument) <= 20:

            cleaned_arguments.append(argument)

        else:

            cleaned_arguments.append("[ARG_REDACTED]")

    return " ".join([executable] + cleaned_arguments)


# ============================================================
# FREE-TEXT SENSITIVE INFORMATION SANITISATION
# ============================================================

CREDENTIAL_PATTERN = re.compile(
    r'(?i)\b(password|passwd|pwd|token|api[_-]?key|'
    r'secret|client_secret|authorization|cookie|'
    r'sessionid|access_token|refresh_token)\b'
    r'(\s*[=:]\s*)("[^"]*"|\'[^\']*\'|\S+)'
)

EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

BEARER_PATTERN = re.compile(
    r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+"
)

# Common domain suffixes, used for free-text sanitisation
DOMAIN_PATTERN = re.compile(
    r"(?i)\b(?:[a-z0-9-]+\.)+"
    r"(?:com|net|org|edu|gov|io|dev|app|"
    r"co|in|uk|de|local|internal)\b"
)


def sanitize_text(value):

    if pd.isna(value) or not str(value).strip():
        return value

    text = str(value)

    # Credentials
    text = CREDENTIAL_PATTERN.sub(
        r"\1\2[REDACTED]",
        text
    )

    # Bearer tokens
    text = BEARER_PATTERN.sub(
        "Bearer [REDACTED]",
        text
    )

    # Email addresses
    text = EMAIL_PATTERN.sub(
        "[EMAIL_REDACTED]",
        text
    )

    # IPv4 addresses
    text = IP_PATTERN.sub(
        lambda match: sanitize_ip(match.group(0)),
        text
    )

    # Domain names
    text = DOMAIN_PATTERN.sub(
        lambda match: sanitize_domain(match.group(0)),
        text
    )

    # Windows user directories
    text = re.sub(
        r"(?i)(\\\\Users\\\\|\\Users\\)"
        r"([^\\]+)",
        lambda m: m.group(1) + pseudonymize(
            m.group(2), "USER"
        ),
        text
    )

    # Linux home directories
    text = re.sub(
        r"(?i)(/home/)([^/\s]+)",
        lambda m: m.group(1) + pseudonymize(
            m.group(2), "USER"
        ),
        text
    )

    # Presidio PII detection
    try:

        results = ANALYZER.analyze(
            text=text,
            language="en"
        )

        # Replace from right to left to preserve offsets
        for result in sorted(
            results,
            key=lambda item: item.start,
            reverse=True
        ):

            if result.score >= 0.65:

                text = (
                    text[:result.start]
                    + f"[{result.entity_type}_REDACTED]"
                    + text[result.end:]
                )

    except Exception:
        # Fail closed if sensitive-data detection fails
        raise RuntimeError(
            "Presidio sanitisation failed. "
            "Analysis has been stopped."
        )

    return text


# ============================================================
# COLUMN NORMALISATION
# ============================================================

def standardize_columns(df, expected_columns):

    df = df.copy()

    df.columns = [
        str(column).strip()
        for column in df.columns
    ]

    # Case-insensitive column matching
    lookup = {
        column.lower(): column
        for column in df.columns
    }

    rename = {}

    for expected in expected_columns:

        actual = lookup.get(expected.lower())

        if actual:
            rename[actual] = expected

    df = df.rename(columns=rename)

    # Add missing expected columns
    for column in expected_columns:

        if column not in df.columns:
            df[column] = ""

    # Remove unexpected columns
    df = df[expected_columns]

    # Normalise all values to strings
    df = df.fillna("").astype(str)

    return df


# ============================================================
# TIMESTAMP NORMALISATION
# ============================================================

def normalize_timestamps(df, column):

    df = df.copy()

    parsed = pd.to_datetime(
        df[column],
        errors="coerce",
        utc=True,
        format="mixed"
    )

    valid = parsed.notna()

    if not valid.any():

        df["Relative Time (s)"] = ""

        return df.drop(columns=[column])

    first_timestamp = parsed[valid].min()

    relative = (
        parsed - first_timestamp
    ).dt.total_seconds()

    # Handle time-only logs crossing midnight
    if (
        parsed[valid].dt.date.nunique() == 1
        and relative.dropna().lt(0).any()
    ):
        relative = relative.where(
            relative >= 0,
            relative + 86400
        )

    df["Relative Time (s)"] = relative.round(3)

    df = df.drop(columns=[column])

    return df


# ============================================================
# PROCMon NORMALISATION
# ============================================================

def process_procmon_csv(source):

    df = pd.read_csv(
        source,
        dtype=str,
        keep_default_na=False,
        on_bad_lines="error"
    )

    df = standardize_columns(
        df,
        PROCMON_COLUMNS
    )

    # Sensitive identifiers
    df["Process Name"] = df["Process Name"].apply(
        sanitize_process
    )

    df["PID"] = df["PID"].apply(
        lambda x: pseudonymize(x, "PID")
        if x.strip() else x
    )

    df["TID"] = df["TID"].apply(
        lambda x: pseudonymize(x, "TID")
        if x.strip() else x
    )

    # Private paths
    df["Path"] = df["Path"].apply(
        sanitize_path
    )

    df["Image Path"] = df["Image Path"].apply(
        sanitize_path
    )

    # Command lines
    df["Command Line"] = df["Command Line"].apply(
        sanitize_command_line
    )

    # Free text
    for column in ["Detail", "Description", "Operation", "Result"]:

        df[column] = df[column].apply(
            sanitize_text
        )

    # Relative time
    df = normalize_timestamps(
        df,
        "Time of Day"
    )

    df = df.drop_duplicates().reset_index(drop=True)

    return df


# ============================================================
# WIRESHARK NORMALISATION
# ============================================================

def process_wireshark_csv(source):

    df = pd.read_csv(
        source,
        dtype=str,
        keep_default_na=False,
        on_bad_lines="error"
    )

    df = standardize_columns(
        df,
        WIRESHARK_COLUMNS
    )

    # Network identifiers
    df["Source"] = df["Source"].apply(
        sanitize_ip
    )

    df["Destination"] = df["Destination"].apply(
        sanitize_ip
    )

    # DNS, TLS and HTTP domains
    for column in [
        "DNS Query",
        "TLS SNI",
        "HTTP Host"
    ]:

        df[column] = df[column].apply(
            sanitize_domain
        )

    # Sanitise protocol details
    df["Protocol"] = df["Protocol"].apply(
        sanitize_text
    )

    # Remove original absolute timestamps
    df = normalize_timestamps(
        df,
        "Timestamp"
    )

    df = df.drop_duplicates().reset_index(drop=True)

    return df


# ============================================================
# FINAL PRIVACY VALIDATION
# ============================================================

def validate_sanitized(df):

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")

    for column in df.columns:

        for value in df[column].astype(str):

            if not value.strip():
                continue

            # Detect obvious credential leakage
            if re.search(
                r'(?i)\b(password|passwd|api[_-]?key|'
                r'access_token|refresh_token)\s*[=:]\s*'
                r'(?!\[REDACTED\])\S+',
                value
            ):
                raise ValueError(
                    "Unresolved credential detected. "
                    "AI submission blocked."
                )

            if EMAIL_PATTERN.search(value):
                raise ValueError(
                    "Unresolved email detected. "
                    "AI submission blocked."
                )

            # Check for remaining valid IPv4 addresses
            for match in IP_PATTERN.findall(value):

                try:
                    ipaddress.ip_address(match)

                    raise ValueError(
                        "Unresolved IP address detected. "
                        "AI submission blocked."
                    )

                except ValueError as error:

                    if "Unresolved IP" in str(error):
                        raise

    return True


# ============================================================
# TOKEN-AWARE CHUNKING
# ============================================================

def chunk_dataframe(
    df,
    max_tokens=MAX_CHUNK_TOKENS,
    max_rows=MAX_CHUNK_ROWS
):

    if df.empty:
        return []

    chunks = []
    current_rows = []

    for _, row in df.iterrows():

        candidate = current_rows + [row.to_dict()]

        candidate_df = pd.DataFrame(
            candidate,
            columns=df.columns
        )

        token_count = estimate_tokens(
            candidate_df
        )

        if current_rows and (
            token_count > max_tokens
            or len(candidate) > max_rows
        ):

            chunks.append(
                pd.DataFrame(
                    current_rows,
                    columns=df.columns
                ).reset_index(drop=True)
            )

            current_rows = [row.to_dict()]

        else:

            current_rows = candidate

    if current_rows:

        chunks.append(
            pd.DataFrame(
                current_rows,
                columns=df.columns
            ).reset_index(drop=True)
        )

    return chunks


# ============================================================
# COMPLETE PROCESSING PIPELINE
# ============================================================

def process_logs(procmon_file, wireshark_file):

    procmon = process_procmon_csv(
        procmon_file
    )

    wireshark = process_wireshark_csv(
        wireshark_file
    )

    # Final privacy validation
    validate_sanitized(procmon)
    validate_sanitized(wireshark)

    # Token-aware chunking
    procmon_chunks = chunk_dataframe(
        procmon
    )

    wireshark_chunks = chunk_dataframe(
        wireshark
    )

    return {

        "procmon": procmon,

        "wireshark": wireshark,

        "procmon_chunks": procmon_chunks,

        "wireshark_chunks": wireshark_chunks,

        "procmon_tokens": estimate_tokens(procmon),

        "wireshark_tokens": estimate_tokens(wireshark),

        "procmon_rows": len(procmon),

        "wireshark_rows": len(wireshark),

        "procmon_chunk_count": len(procmon_chunks),

        "wireshark_chunk_count": len(wireshark_chunks)

    }
