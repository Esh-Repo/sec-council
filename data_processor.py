
"""
data_processor.py

Local security-log preprocessing.

Features:
- HMAC-based consistent pseudonymisation
- Presidio-based sensitive-data detection
- Credential, email, IP and domain sanitisation
- Procmon and Wireshark normalisation
- Relative timestamp conversion
- Procmon event aggregation
- Wireshark duplicate removal with source references
- Token estimation and token-aware chunking
- Final privacy validation
- Live progress callbacks

No external API calls are made by this module.
"""

import os
import re
import hmac
import hashlib
import ipaddress
import shlex

from functools import lru_cache

import pandas as pd
from dotenv import load_dotenv
import tiktoken


load_dotenv()


# ============================================================
# CONFIGURATION
# ============================================================

PSEUDONYM_KEY = os.getenv("DATA_PSEUDONYM_KEY", "")

MAX_CHUNK_TOKENS = 4500
MAX_CHUNK_ROWS = 500
TOKEN_ENCODING = "cl100k_base"

PRESIDIO_ENABLED = (
    os.getenv("PRESIDIO_ENABLED", "true").strip().lower()
    in {"true", "1", "yes"}
)

PRESIDIO_MIN_SCORE = 0.65

MAX_SOURCE_REFERENCES = 100

if len(PSEUDONYM_KEY) < 32:
    raise RuntimeError(
        "DATA_PSEUDONYM_KEY must contain at least 32 characters."
    )


# ============================================================
# EXPECTED COLUMNS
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
# SAFE VALUE HANDLING
# ============================================================

def safe_string(value):
    """Convert a value to a safe, stripped string."""

    if value is None:
        return ""

    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    return str(value).strip()


def report_progress(callback, percentage, message):
    """Report progress as a fraction between 0 and 1."""

    if callback is None:
        return

    percentage = max(
        0.0,
        min(100.0, float(percentage))
    )

    callback(percentage / 100, str(message))


# ============================================================
# TOKENIZER
# ============================================================

try:
    TOKENIZER = tiktoken.get_encoding(TOKEN_ENCODING)
except Exception:
    TOKENIZER = None


def estimate_tokens(data):
    """Estimate tokens for text, dictionaries, or DataFrames."""

    if isinstance(data, pd.DataFrame):

        text = data.to_csv(
            index=False,
            lineterminator="\n"
        )

    elif isinstance(data, (dict, list, tuple)):

        text = str(data)

    else:

        text = str(data)

    if TOKENIZER is not None:

        return len(
            TOKENIZER.encode(text)
        )

    return max(1, len(text) // 3)


# ============================================================
# CONSISTENT PSEUDONYMISATION
# ============================================================

def pseudonymize(value, category):
    """
    Generate a stable, keyed pseudonym.

    The same value and category produce the same pseudonym
    within assessments using the same key.
    """

    value = safe_string(value)

    if not value:
        return ""

    canonical_value = value.lower()

    digest = hmac.new(
        PSEUDONYM_KEY.encode("utf-8"),
        f"{category}:{canonical_value}".encode("utf-8"),
        hashlib.sha256
    ).hexdigest()[:12]

    return f"{category}_{digest.upper()}"


# ============================================================
# PRESIDIO - LAZY INITIALISATION
# ============================================================

_ANALYZER = None


def get_analyzer():
    """Initialise Presidio only when required."""

    global _ANALYZER

    if _ANALYZER is not None:
        return _ANALYZER

    try:

        from presidio_analyzer import AnalyzerEngine
        from presidio_analyzer.nlp_engine import NlpEngineProvider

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

        _ANALYZER = AnalyzerEngine(
            nlp_engine=nlp_engine,
            supported_languages=["en"]
        )

        return _ANALYZER

    except Exception as error:

        raise RuntimeError(
            "Could not initialise Presidio. "
            "Privacy scanning cannot continue. "
            "Check that Presidio, spaCy and en_core_web_sm "
            "are installed. "
            f"Details: {error}"
        ) from error


# ============================================================
# REGULAR EXPRESSIONS
# ============================================================

CREDENTIAL_PATTERN = re.compile(
    r'(?i)\b(password|passwd|pwd|token|api[_-]?key|'
    r'secret|client_secret|authorization|cookie|'
    r'sessionid|access_token|refresh_token)\b'
    r'(\s*[=:]\s*)("[^"]*"|\'[^\']*\'|\S+)'
)

BEARER_PATTERN = re.compile(
    r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+"
)

EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

IPV4_PATTERN = re.compile(
    r"(?<![a-zA-Z0-9])"
    r"(?:\d{1,3}\.){3}\d{1,3}"
    r"(?![a-zA-Z0-9])"
)

IPV6_CANDIDATE_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])"
    r"[0-9A-Fa-f:]{3,}"
    r"(?![A-Za-z0-9])"
)

DOMAIN_PATTERN = re.compile(
    r"(?i)\b(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+"
    r"(?:com|net|org|edu|gov|io|dev|app|"
    r"co|in|uk|de|local|internal|cloud|info|biz)\b"
)

WINDOWS_USER_PATTERN = re.compile(
    r"(?i)(\\Users\\)([^\\]+)"
)

LINUX_USER_PATTERN = re.compile(
    r"(?i)(/home/)([^/\s]+)"
)

REDACTED_MARKER = "[REDACTED]"


# ============================================================
# IP SANITISATION
# ============================================================

def sanitize_ip(value):
    """Pseudonymise IPv4 or IPv6 addresses."""

    value = safe_string(value)

    if not value:
        return ""

    candidate = value.strip()

    # Remove brackets around IPv6 addresses.
    if candidate.startswith("[") and candidate.endswith("]"):
        candidate = candidate[1:-1]

    # Handle IPv4/IPv6 addresses.
    try:

        address = ipaddress.ip_address(candidate)

        category = (
            "PRIVATE_IP"
            if address.is_private
            else "PUBLIC_IP"
        )

        return pseudonymize(
            str(address),
            category
        )

    except ValueError:
        pass

    # Non-IP values are treated as hostnames.
    return sanitize_domain(candidate)


# ============================================================
# DOMAIN SANITISATION
# ============================================================

def sanitize_domain(value):
    """Pseudonymise hostnames and domains."""

    value = safe_string(value).lower()

    if not value:
        return ""

    candidate = value.strip()

    # Remove an optional URL scheme.
    candidate = re.sub(
        r"(?i)^https?://",
        "",
        candidate
    )

    # Remove URL path and query components.
    candidate = re.split(
        r"[/?#]",
        candidate,
        maxsplit=1
    )[0]

    # Handle bracketed IPv6 with optional port.
    if candidate.startswith("[") and "]" in candidate:

        candidate = candidate[
            1:candidate.index("]")
        ]

    try:

        address = ipaddress.ip_address(candidate)

        category = (
            "PRIVATE_IP"
            if address.is_private
            else "PUBLIC_IP"
        )

        return pseudonymize(
            str(address),
            category
        )

    except ValueError:
        pass

    # Remove numeric port from hostname:port.
    if candidate.count(":") == 1:

        host, port = candidate.rsplit(":", 1)

        if port.isdigit():
            candidate = host

    candidate = candidate.rstrip(".")

    if not candidate:
        return "[DOMAIN_REDACTED]"

    return pseudonymize(
        candidate,
        "DOMAIN"
    )


# ============================================================
# PATH SANITISATION
# ============================================================

SAFE_PATH_COMPONENTS = {
    "windows",
    "system32",
    "syswow64",
    "program files",
    "program files (x86)",
    "programdata",
    "users",
    "windowsapps",
    "system volume information",
    "etc",
    "var",
    "tmp",
    "usr",
    "bin",
    "sbin",
    "lib",
    "lib64",
    "opt",
    "dev",
    "proc",
    "home"
}


def sanitize_path(value):
    """
    Sanitise paths while preserving useful structure.

    Drive letters, separators, common system directories and
    file extensions are retained. Variable path components
    are pseudonymised.
    """

    value = safe_string(value)

    if not value:
        return ""

    path = value.replace("/", "\\")

    drive = ""

    if re.match(r"^[A-Za-z]:", path):

        drive = path[:2]
        path = path[2:]

    absolute = path.startswith("\\")

    components = [
        component
        for component in path.split("\\")
        if component
    ]

    cleaned = []

    for index, component in enumerate(components):

        lower_component = component.lower()

        if lower_component in SAFE_PATH_COMPONENTS:

            cleaned.append(component)
            continue

        if lower_component in {".", ".."}:

            cleaned.append(component)
            continue

        # Preserve file extensions, but pseudonymise filenames.
        extension = ""

        if "." in component and not component.startswith("."):

            extension = (
                "."
                + component.rsplit(".", 1)[-1][:12]
            )

        # Preserve the final extension only.
        cleaned.append(
            pseudonymize(component, "PATH") + extension
        )

    result = "\\".join(cleaned)

    if absolute:
        result = "\\" + result

    if drive:
        result = drive + result

    return result or "[PATH_REDACTED]"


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
    "runtimebroker.exe",
    "system idle process",
    "idle"
}


def sanitize_process(value):
    """Preserve known system process names and pseudonymise others."""

    value = safe_string(value)

    if not value:
        return ""

    if value.lower() in SAFE_SYSTEM_PROCESSES:
        return value

    extension = ""

    if "." in value:

        extension = (
            "."
            + value.rsplit(".", 1)[-1][:12]
        )

    return (
        pseudonymize(value, "PROCESS")
        + extension
    )


# ============================================================
# CACHED PRESIDIO SCANNING
# ============================================================

@lru_cache(maxsize=8192)
def presidio_redact_cached(text):
    """Detect and redact recognised personal information."""

    if not PRESIDIO_ENABLED or not text:
        return text

    analyzer = get_analyzer()

    results = analyzer.analyze(
        text=text,
        language="en"
    )

    for result in sorted(
        results,
        key=lambda item: item.start,
        reverse=True
    ):

        if result.score >= PRESIDIO_MIN_SCORE:

            replacement = (
                f"[{result.entity_type}_REDACTED]"
            )

            text = (
                text[:result.start]
                + replacement
                + text[result.end:]
            )

    return text


# ============================================================
# FREE TEXT SANITISATION
# ============================================================

@lru_cache(maxsize=16384)
def sanitize_text_cached(value):
    """Sanitise free-text values."""

    if not value:
        return ""

    text = safe_string(value)

    # Credentials in key=value or key:value format.
    text = CREDENTIAL_PATTERN.sub(
        r"\1\2[REDACTED]",
        text
    )

    # Bearer tokens.
    text = BEARER_PATTERN.sub(
        "Bearer [REDACTED]",
        text
    )

    # Email addresses.
    text = EMAIL_PATTERN.sub(
        "[EMAIL_REDACTED]",
        text
    )

    # IPv4 addresses.
    text = IPV4_PATTERN.sub(
        lambda match: sanitize_ip(match.group(0)),
        text
    )

    # IPv6 addresses.
    def replace_ipv6(match):

        candidate = match.group(0)

        if ":" not in candidate:
            return candidate

        try:

            address = ipaddress.IPv6Address(candidate)

            category = (
                "PRIVATE_IP"
                if address.is_private
                else "PUBLIC_IP"
            )

            return pseudonymize(
                str(address),
                category
            )

        except ValueError:

            return candidate

    text = IPV6_CANDIDATE_PATTERN.sub(
        replace_ipv6,
        text
    )

    # Domains.
    text = DOMAIN_PATTERN.sub(
        lambda match: sanitize_domain(match.group(0)),
        text
    )

    # Windows usernames.
    text = WINDOWS_USER_PATTERN.sub(
        lambda match: (
            match.group(1)
            + pseudonymize(match.group(2), "USER")
        ),
        text
    )

    # Linux usernames.
    text = LINUX_USER_PATTERN.sub(
        lambda match: (
            match.group(1)
            + pseudonymize(match.group(2), "USER")
        ),
        text
    )

    # Presidio scanning.
    try:

        text = presidio_redact_cached(text)

    except Exception as error:

        raise RuntimeError(
            "Presidio sanitisation failed. "
            "AI submission blocked."
        ) from error

    return text


def sanitize_text(value):
    """Sanitise an arbitrary text value."""

    text = safe_string(value)

    if not text:
        return ""

    return sanitize_text_cached(text)


# ============================================================
# COMMAND LINE SANITISATION
# ============================================================

SENSITIVE_OPTIONS = {
    "--password",
    "-password",
    "--passwd",
    "--token",
    "-token",
    "--secret",
    "--apikey",
    "--api-key",
    "--client-secret",
    "--access-token",
    "--refresh-token",
    "--username",
    "--user",
    "--credential",
    "--cookie",
    "--authorization",
    "-p"
}


def sanitize_command_line_cached(value):
    """
    Sanitise command-line arguments.

    Preserves executable names and switches while redacting
    arbitrary argument values and credential values.
    """

    value = safe_string(value)

    if not value:
        return ""

    # Redact common inline credentials before parsing.
    value = CREDENTIAL_PATTERN.sub(
        r"\1\2[REDACTED]",
        value
    )

    value = BEARER_PATTERN.sub(
        "Bearer [REDACTED]",
        value
    )

    try:

        arguments = shlex.split(
            value,
            posix=False
        )

    except ValueError:

        return "[COMMAND_LINE_REDACTED]"

    if not arguments:
        return "[COMMAND_LINE_REDACTED]"

    # Retain executable basename, not the original path.
    executable = arguments[0].strip('"').strip("'")

    executable = re.split(
        r"[\\/]",
        executable
    )[-1]

    executable = sanitize_process(executable)

    cleaned_arguments = []

    redact_next = False

    for argument in arguments[1:]:

        argument = argument.strip('"').strip("'")

        if not argument:
            continue

        lower_argument = argument.lower()

        if redact_next:

            cleaned_arguments.append("[REDACTED]")
            redact_next = False
            continue

        # Handle --password value.
        if lower_argument in SENSITIVE_OPTIONS:

            cleaned_arguments.append(argument)
            redact_next = True
            continue

        # Handle --password=value.
        if argument.startswith("--") and "=" in argument:

            option, _ = argument.split("=", 1)

            if option.lower() in SENSITIVE_OPTIONS:

                cleaned_arguments.append(
                    option + "=[REDACTED]"
                )

                continue

            cleaned_arguments.append(
                option + "=[ARG_REDACTED]"
            )

            continue

        # Preserve switches without their attached values.
        if argument.startswith("-"):

            cleaned_arguments.append(argument)
            continue

        # Preserve short Windows switches such as /c.
        if (
            argument.startswith("/")
            and len(argument) <= 4
            and not re.search(r"[\\/]", argument[1:])
        ):

            cleaned_arguments.append(argument)
            continue

        # Do not disclose arbitrary argument values.
        cleaned_arguments.append("[ARG_REDACTED]")

    return " ".join(
        [executable] + cleaned_arguments
    )


# Keep compatibility with callers using this function name.
@lru_cache(maxsize=8192)
def _cached_command_line(value):
    return sanitize_command_line_cached(value)


def sanitize_command_line(value):

    text = safe_string(value)

    if not text:
        return ""

    return _cached_command_line(text)


# ============================================================
# CSV READING
# ============================================================

def read_csv_file(source, description):
    """Read CSV data without converting empty cells to NaN."""

    try:

        if hasattr(source, "seek"):
            source.seek(0)

        df = pd.read_csv(
            source,
            dtype=str,
            keep_default_na=False,
            on_bad_lines="error",
            low_memory=False
        )

        if df.empty:

            raise ValueError(
                f"{description} CSV is empty."
            )

        return df

    except Exception as error:

        raise ValueError(
            f"Could not read {description} CSV: {error}"
        ) from error


# ============================================================
# COLUMN NORMALISATION
# ============================================================

def standardize_columns(df, expected_columns):
    """Normalise column names and ensure expected columns exist."""

    df = df.copy()

    df.columns = [
        str(column).strip()
        for column in df.columns
    ]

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

    if df.columns.duplicated().any():

        duplicates = (
            df.columns[df.columns.duplicated()].tolist()
        )

        raise ValueError(
            "CSV contains duplicate columns after "
            f"normalisation: {duplicates}"
        )

    for column in expected_columns:

        if column not in df.columns:
            df[column] = ""

    return (
        df[expected_columns]
        .fillna("")
        .astype(str)
    )


# ============================================================
# TIMESTAMP NORMALISATION
# ============================================================

def normalize_timestamps(df, column):
    """
    Convert timestamps to relative seconds.

    Supports:
    - Time-only timestamps
    - Absolute timestamps
    - Midnight rollover in time-only timestamps
    """

    df = df.copy()

    raw = df[column].map(safe_string)

    if raw.empty:

        df["Relative Time (s)"] = ""
        return df.drop(columns=[column])

    first_nonempty = next(
        (value for value in raw if value),
        ""
    )

    if not first_nonempty:

        df["Relative Time (s)"] = ""
        return df.drop(columns=[column])

    # Detect time-only values such as 14:22:31.125.
    time_only = bool(
        re.match(
            r"^\d{1,2}:\d{2}:\d{2}(?:\.\d+)?$",
            first_nonempty
        )
    )

    if time_only:

        parsed = pd.to_timedelta(
            raw,
            errors="coerce"
        )

        seconds = parsed.dt.total_seconds()

        adjusted = []

        day_offset = 0
        previous = None

        for current in seconds:

            if pd.isna(current):

                adjusted.append(float("nan"))
                continue

            current = float(current)

            # Detect midnight rollover.
            if (
                previous is not None
                and current < previous - 43200
            ):

                day_offset += 86400

            adjusted.append(
                current + day_offset
            )

            previous = current

        values = pd.Series(
            adjusted,
            index=df.index,
            dtype="float64"
        )

    else:

        try:

            parsed = pd.to_datetime(
                raw,
                errors="coerce",
                utc=True,
                format="mixed"
            )

        except (TypeError, ValueError):

            parsed = pd.to_datetime(
                raw,
                errors="coerce",
                utc=True
            )

        valid = parsed.notna()

        if not valid.any():

            df["Relative Time (s)"] = ""
            return df.drop(columns=[column])

        values = (
            parsed - parsed[valid].min()
        ).dt.total_seconds()

    valid_values = values.dropna()

    if valid_values.empty:

        relative = pd.Series(
            [""] * len(df),
            index=df.index
        )

    else:

        first_valid = valid_values.min()

        relative = (
            values - first_valid
        ).round(3)

        relative = relative.map(
            lambda value: (
                ""
                if pd.isna(value)
                else float(value)
            )
        )

    df["Relative Time (s)"] = relative

    return df.drop(columns=[column])


# ============================================================
# PROCMON SANITISATION
# ============================================================

def process_procmon_csv(
    source,
    progress_callback=None,
    progress_start=10,
    progress_end=40
):
    """Read and sanitise Procmon records."""

    report_progress(
        progress_callback,
        progress_start,
        "Reading Procmon CSV"
    )

    df = read_csv_file(
        source,
        "Procmon"
    )

    df = standardize_columns(
        df,
        PROCMON_COLUMNS
    )

    # CSV line number starts at 2 because line 1 is the header.
    df.insert(
        0,
        "Source Row",
        range(2, len(df) + 2)
    )

    total = len(df)

    report_progress(
        progress_callback,
        progress_start + 2,
        f"Sanitising {total:,} Procmon records"
    )

    columns = {
        "Process Name": sanitize_process,
        "PID": lambda value: pseudonymize(value, "PID"),
        "TID": lambda value: pseudonymize(value, "TID"),
        "Path": sanitize_path,
        "Image Path": sanitize_path,
        "Command Line": sanitize_command_line,
        "Detail": sanitize_text,
        "Description": sanitize_text,
        "Operation": sanitize_text,
        "Result": sanitize_text
    }

    for column, sanitizer in columns.items():

        report_progress(
            progress_callback,
            progress_start + 3,
            f"Sanitising Procmon field: {column}"
        )

        unique_values = df[column].unique()

        mapping = {
            value: sanitizer(value)
            for value in unique_values
        }

        df[column] = df[column].map(mapping)

    report_progress(
        progress_callback,
        progress_start + 24,
        "Normalising Procmon timestamps"
    )

    df = normalize_timestamps(
        df,
        "Time of Day"
    )

    report_progress(
        progress_callback,
        progress_end,
        "Procmon sanitisation completed"
    )

    return df


# ============================================================
# WIRESHARK SANITISATION
# ============================================================

def process_wireshark_csv(
    source,
    progress_callback=None,
    progress_start=45,
    progress_end=70
):
    """Read and sanitise Wireshark records."""

    report_progress(
        progress_callback,
        progress_start,
        "Reading Wireshark CSV"
    )

    df = read_csv_file(
        source,
        "Wireshark"
    )

    df = standardize_columns(
        df,
        WIRESHARK_COLUMNS
    )

    df.insert(
        0,
        "Source Row",
        range(2, len(df) + 2)
    )

    columns = {
        "Source": sanitize_ip,
        "Destination": sanitize_ip,
        "DNS Query": sanitize_domain,
        "TLS SNI": sanitize_domain,
        "HTTP Host": sanitize_domain,
        "Protocol": sanitize_text
    }

    for column, sanitizer in columns.items():

        report_progress(
            progress_callback,
            progress_start + 5,
            f"Sanitising Wireshark field: {column}"
        )

        unique_values = df[column].unique()

        mapping = {
            value: sanitizer(value)
            for value in unique_values
        }

        df[column] = df[column].map(mapping)

    report_progress(
        progress_callback,
        progress_start + 18,
        "Normalising Wireshark timestamps"
    )

    df = normalize_timestamps(
        df,
        "Timestamp"
    )

    df = df.reset_index(drop=True)

    report_progress(
        progress_callback,
        progress_end,
        "Wireshark sanitisation completed"
    )

    return df


# ============================================================
# PROCMON AGGREGATION
# ============================================================

IMPORTANT_OPERATIONS = {
    "process create",
    "process exit",
    "load image",
    "regsetvalue",
    "regdeletevalue",
    "regdeletekey",
    "writefile",
    "setrenameinformationfile",
    "setdispositioninformationfile",
    "deviceiocontrol",
    "tcp connect",
    "tcp send",
    "tcp receive"
}


def is_important_event(operation):
    """Identify Procmon operations that should not be aggregated."""

    operation = safe_string(operation).lower()

    if operation in IMPORTANT_OPERATIONS:
        return True

    important_terms = (
        "process create",
        "regset",
        "regdelete",
        "writefile",
        "delete",
        "tcp connect",
        "tcp send",
        "tcp receive",
        "load image"
    )

    return any(
        term in operation
        for term in important_terms
    )


def aggregate_procmon(df, progress_callback=None):
    """
    Aggregate repetitive Procmon records.

    Important operations remain individual records.
    Routine events are grouped by their event attributes.
    """

    if df.empty:
        return df.copy()

    report_progress(
        progress_callback,
        74,
        "Aggregating repetitive Procmon activity"
    )

    df = df.copy()

    if "Relative Time (s)" not in df.columns:
        df["Relative Time (s)"] = ""

    if "Source Row" not in df.columns:
        df["Source Row"] = ""

    numeric_times = pd.to_numeric(
        df["Relative Time (s)"],
        errors="coerce"
    )

    df["Event Count"] = 1

    df["First Seen (s)"] = numeric_times
    df["Last Seen (s)"] = numeric_times

    df["Source Rows"] = (
        df["Source Row"].astype(str)
    )

    df["Source Rows Omitted"] = 0

    important_mask = (
        df["Operation"].apply(is_important_event)
    )

    important = df[important_mask].copy()
    routine = df[~important_mask].copy()

    if routine.empty:

        for column in (
            "First Seen (s)",
            "Last Seen (s)"
        ):

            important[column] = important[column].map(
                lambda value: (
                    ""
                    if pd.isna(value)
                    else value
                )
            )

        return important.reset_index(drop=True)

    excluded_columns = {
        "Source Row",
        "Relative Time (s)",
        "Event Count",
        "First Seen (s)",
        "Last Seen (s)",
        "Source Rows",
        "Source Rows Omitted"
    }

    group_columns = [
        column
        for column in routine.columns
        if column not in excluded_columns
    ]

    if not group_columns:
        return df.reset_index(drop=True)

    routine["_Numeric Time"] = pd.to_numeric(
        routine["Relative Time (s)"],
        errors="coerce"
    )

    def collect_source_rows(values):

        rows = values.astype(str).tolist()

        return ",".join(
            rows[:MAX_SOURCE_REFERENCES]
        )

    def count_omitted_rows(values):

        return max(
            0,
            len(values) - MAX_SOURCE_REFERENCES
        )

    grouped = (
        routine.groupby(
            group_columns,
            dropna=False,
            sort=False
        )
        .agg(
            **{
                "Source Row": ("Source Row", "first"),
                "Event Count": ("Source Row", "count"),
                "First Seen (s)": ("_Numeric Time", "min"),
                "Last Seen (s)": ("_Numeric Time", "max"),
                "Source Rows": (
                    "Source Row",
                    collect_source_rows
                ),
                "Source Rows Omitted": (
                    "Source Row",
                    count_omitted_rows
                )
            }
        )
        .reset_index()
    )

    combined = pd.concat(
        [important, grouped],
        ignore_index=True,
        sort=False
    )

    for column in (
        "First Seen (s)",
        "Last Seen (s)"
    ):

        combined[column] = combined[column].map(
            lambda value: (
                ""
                if pd.isna(value)
                else value
            )
        )

    combined["_Sort Time"] = pd.to_numeric(
        combined["First Seen (s)"],
        errors="coerce"
    )

    combined = (
        combined.sort_values(
            by="_Sort Time",
            na_position="last",
            kind="stable"
        )
        .drop(columns=["_Sort Time"])
        .reset_index(drop=True)
    )

    report_progress(
        progress_callback,
        78,
        (
            f"Procmon reduced from {len(df):,} "
            f"to {len(combined):,} records"
        )
    )

    return combined


# ============================================================
# WIRESHARK DEDUPLICATION
# ============================================================

def optimise_wireshark(df, progress_callback=None):
    """
    Remove duplicate Wireshark records.

    Retains the first source row and a list of source references.
    """

    report_progress(
        progress_callback,
        80,
        "Removing duplicate Wireshark records"
    )

    if df.empty:
        return df.copy()

    df = df.copy()

    if "Source Row" not in df.columns:
        df["Source Row"] = ""

    comparison_columns = [
        column
        for column in df.columns
        if column != "Source Row"
    ]

    if not comparison_columns:
        return df.reset_index(drop=True)

    if not df.duplicated(
        subset=comparison_columns
    ).any():

        return df.reset_index(drop=True)

    def collect_source_rows(values):

        rows = values.astype(str).tolist()

        return ",".join(
            rows[:MAX_SOURCE_REFERENCES]
        )

    grouped = (
        df.groupby(
            comparison_columns,
            dropna=False,
            sort=False
        )
        .agg(
            **{
                "Source Row": ("Source Row", "first"),
                "Source Rows": (
                    "Source Row",
                    collect_source_rows
                ),
                "Duplicate Count": (
                    "Source Row",
                    "count"
                )
            }
        )
        .reset_index()
    )

    return grouped.reset_index(drop=True)


# ============================================================
# FINAL PRIVACY VALIDATION
# ============================================================

def validate_sanitized(df):
    """
    Validate processed data for common unresolved sensitive values.

    This is a secondary detection layer, not proof of anonymity.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Expected a pandas DataFrame."
        )

    for column in df.columns:

        for raw_value in df[column].astype(str):

            value = safe_string(raw_value)

            if not value:
                continue

            # Credential assignments.
            credential_match = re.search(
                r'(?i)\b(password|passwd|pwd|api[_-]?key|'
                r'access_token|refresh_token|client_secret|'
                r'authorization|cookie|sessionid|secret|token)'
                r'\s*[=:]\s*'
                r'(?!\[REDACTED\])'
                r'(?!["\']?\[REDACTED\])\S+',
                value
            )

            if credential_match:

                raise ValueError(
                    "Unresolved credential detected. "
                    "AI submission blocked."
                )

            # Bearer tokens.
            if re.search(
                r"(?i)\bBearer\s+(?!\[REDACTED\])\S+",
                value
            ):

                raise ValueError(
                    "Unresolved bearer token detected. "
                    "AI submission blocked."
                )

            # Email addresses.
            if EMAIL_PATTERN.search(value):

                raise ValueError(
                    "Unresolved email detected. "
                    "AI submission blocked."
                )

            # IPv4 addresses.
            for match in IPV4_PATTERN.findall(value):

                try:
                    ipaddress.IPv4Address(match)

                except ValueError:
                    continue

                raise ValueError(
                    "Unresolved IPv4 address detected. "
                    "AI submission blocked."
                )

            # IPv6 addresses.
            for match in IPV6_CANDIDATE_PATTERN.findall(value):

                if ":" not in match:
                    continue

                try:
                    ipaddress.IPv6Address(match)

                except ValueError:
                    continue

                raise ValueError(
                    "Unresolved IPv6 address detected. "
                    "AI submission blocked."
                )

            # Known domain suffixes.
            if DOMAIN_PATTERN.search(value):

                raise ValueError(
                    "Unresolved domain detected. "
                    "AI submission blocked."
                )

    return True


# ============================================================
# TOKEN-AWARE CHUNKING
# ============================================================

def chunk_dataframe(
    df,
    max_tokens=MAX_CHUNK_TOKENS,
    max_rows=MAX_CHUNK_ROWS
):
    """Split a DataFrame into approximate token-limited chunks."""

    if df.empty:
        return []

    if max_tokens < 1 or max_rows < 1:

        raise ValueError(
            "Chunk token and row limits must be positive."
        )

    chunks = []

    current_rows = []
    current_tokens = 0

    for row in df.to_dict("records"):

        row_tokens = estimate_tokens(row)

        if current_rows and (
            current_tokens + row_tokens > max_tokens
            or len(current_rows) >= max_rows
        ):

            chunks.append(
                pd.DataFrame(current_rows)
            )

            current_rows = []
            current_tokens = 0

        # An individual oversized row is retained as its own chunk.
        current_rows.append(row)
        current_tokens += row_tokens

        if len(current_rows) >= max_rows:

            chunks.append(
                pd.DataFrame(current_rows)
            )

            current_rows = []
            current_tokens = 0

    if current_rows:

        chunks.append(
            pd.DataFrame(current_rows)
        )

    return chunks


# ============================================================
# COMPLETE PROCESSING PIPELINE
# ============================================================

def process_logs(
    procmon_file,
    wireshark_file,
    progress_callback=None
):
    """
    Complete local preprocessing pipeline.

    Returns:
        Dictionary containing sanitised DataFrames,
        chunks, token estimates and processing statistics.
    """

    # --------------------------------------------------------
    # 1. PROCMON
    # --------------------------------------------------------

    procmon = process_procmon_csv(
        procmon_file,
        progress_callback=progress_callback,
        progress_start=5,
        progress_end=40
    )

    procmon_original_rows = len(procmon)

    # --------------------------------------------------------
    # 2. WIRESHARK
    # --------------------------------------------------------

    wireshark = process_wireshark_csv(
        wireshark_file,
        progress_callback=progress_callback,
        progress_start=45,
        progress_end=70
    )

    wireshark_original_rows = len(wireshark)

    # --------------------------------------------------------
    # 3. AGGREGATION AND DEDUPLICATION
    # --------------------------------------------------------

    procmon = aggregate_procmon(
        procmon,
        progress_callback
    )

    wireshark = optimise_wireshark(
        wireshark,
        progress_callback
    )

    # --------------------------------------------------------
    # 4. PRIVACY VALIDATION
    # --------------------------------------------------------

    report_progress(
        progress_callback,
        84,
        "Validating sanitised Procmon data"
    )

    validate_sanitized(procmon)

    report_progress(
        progress_callback,
        87,
        "Validating sanitised Wireshark data"
    )

    validate_sanitized(wireshark)

    # --------------------------------------------------------
    # 5. TOKEN ESTIMATION
    # --------------------------------------------------------

    report_progress(
        progress_callback,
        90,
        "Estimating token usage"
    )

    procmon_tokens = estimate_tokens(procmon)

    wireshark_tokens = estimate_tokens(wireshark)

    total_tokens = (
        procmon_tokens + wireshark_tokens
    )

    # --------------------------------------------------------
    # 6. CHUNKING
    # --------------------------------------------------------

    report_progress(
        progress_callback,
        93,
        "Creating Procmon chunks"
    )

    procmon_chunks = chunk_dataframe(procmon)

    report_progress(
        progress_callback,
        96,
        "Creating Wireshark chunks"
    )

    wireshark_chunks = chunk_dataframe(wireshark)

    # --------------------------------------------------------
    # 7. RESULT
    # --------------------------------------------------------

    result = {
        "procmon": procmon,
        "wireshark": wireshark,

        "procmon_chunks": procmon_chunks,
        "wireshark_chunks": wireshark_chunks,

        "procmon_tokens": procmon_tokens,
        "wireshark_tokens": wireshark_tokens,
        "total_tokens": total_tokens,

        "procmon_rows": len(procmon),
        "wireshark_rows": len(wireshark),

        "procmon_original_rows": procmon_original_rows,
        "procmon_aggregated_rows": len(procmon),

        "procmon_rows_reduced": (
            procmon_original_rows - len(procmon)
        ),

        "wireshark_original_rows": wireshark_original_rows,

        "wireshark_rows_reduced": (
            wireshark_original_rows - len(wireshark)
        ),

        "procmon_chunk_count": len(procmon_chunks),
        "wireshark_chunk_count": len(wireshark_chunks)
    }

    report_progress(
        progress_callback,
        100,
        "Processing and privacy validation completed"
    )

    return result
