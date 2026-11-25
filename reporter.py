import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd


# ==================================================
# GENERAL HELPERS
# ==================================================

def safe_text(value, default="Not provided"):
    """Convert values safely into readable text."""

    if value is None:
        return default

    if isinstance(value, str):
        return value if value.strip() else default

    if isinstance(value, (dict, list)):
        return json.dumps(
            value,
            indent=2,
            ensure_ascii=False,
            default=str
        )

    try:
        if pd.isna(value):
            return default
    except (TypeError, ValueError):
        pass

    return str(value)


def safe_list(value):
    """Normalise a value into a list."""

    if isinstance(value, list):
        return value

    if isinstance(value, str) and value.strip():
        return [value]

    return []


def normalize_severity(value):
    """Normalize severity labels."""

    severity = str(value or "Unknown").strip().upper()

    allowed = {
        "CRITICAL": "Critical",
        "HIGH": "High",
        "MEDIUM": "Medium",
        "LOW": "Low",
        "INFORMATIONAL": "Informational",
        "INFO": "Informational"
    }

    return allowed.get(severity, "Unknown")


def get_findings(assessment):
    """Extract valid findings from an assessment."""

    if not isinstance(assessment, dict):
        return []

    findings = assessment.get("findings", [])

    if not isinstance(findings, list):
        return []

    return [
        finding
        for finding in findings
        if isinstance(finding, dict)
    ]


def get_recommendations(assessment):
    """Normalise recommendations."""

    if not isinstance(assessment, dict):
        return []

    return [
        item
        for item in safe_list(
            assessment.get("recommendations", [])
        )
        if isinstance(item, (str, dict))
    ]


def generate_unique_report_filenames():
    """
    Generate unique report filenames using a UTC timestamp and
    an 8-character random hex suffix.
    """

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    unique_id = uuid4().hex[:8]
    stamp_id = f"{timestamp}_{unique_id}"

    return {
        "timestamp": timestamp,
        "unique_id": unique_id,
        "markdown": f"security_assessment_{stamp_id}.md",
        "json": f"security_assessment_{stamp_id}.json",
        "csv": f"security_findings_{stamp_id}.csv"
    }


# ==================================================
# FINDING SUMMARY
# ==================================================

def summarize_findings(findings):
    """Count findings by severity."""

    summary = {
        "Critical": 0,
        "High": 0,
        "Medium": 0,
        "Low": 0,
        "Informational": 0,
        "Unknown": 0
    }

    for finding in findings:
        severity = normalize_severity(
            finding.get("severity")
        )

        summary[severity] += 1

    return summary


# ==================================================
# AGENT STATUS
# ==================================================

def get_agent_status(agent):
    """Determine agent status using analyzer output."""

    if not isinstance(agent, dict):
        return "not_available"

    status = str(agent.get("status", "")).lower()

    if status == "success":
        return "success"

    if status == "failed":
        return "failed"

    return "unknown"


def build_agent_summary(agent_results):
    """Build safe diagnostic information for each agent."""

    if not isinstance(agent_results, dict):
        agent_results = {}

    summary = {}

    for name in ("groq", "openrouter"):
        agent = agent_results.get(name, {})

        if not isinstance(agent, dict):
            agent = {}

        summary[name] = {
            "status": get_agent_status(agent),
            "agent": agent.get("agent", name),
            "model": agent.get("model", "Not provided"),
            "summary": agent.get("summary", ""),
            "overall_risk": agent.get(
                "overall_risk", "UNKNOWN"
            ),
            "findings_count": len(
                get_findings(agent)
            ),
            "estimated_input_tokens": agent.get(
                "estimated_input_tokens"
            ),
            "error": agent.get("error"),
            "diagnostic_details": agent.get(
                "diagnostic_details"
            ),
            "evidence_selection": agent.get(
                "evidence_selection", {}
            ),
            "limitations": safe_list(
                agent.get("limitations", [])
            )
        }

    return summary


def build_chair_summary(final_assessment):
    """Summarise Gemini chair execution."""

    if not isinstance(final_assessment, dict):
        final_assessment = {}

    return {
        "provider": final_assessment.get(
            "chair_model", "Gemini"
        ),
        "status": final_assessment.get(
            "status", "unknown"
        ),
        "estimated_input_tokens": final_assessment.get(
            "estimated_input_tokens"
        ),
        "error": final_assessment.get("error"),
        "diagnostic_details": final_assessment.get(
            "diagnostic_details"
        )
    }


# ==================================================
# BUILD CONSOLIDATED REPORT
# ==================================================

def generate_report(analysis_results, processed_data=None):
    """Generate the consolidated security assessment."""

    if not isinstance(analysis_results, dict):
        raise ValueError("Invalid analysis results.")

    if not isinstance(processed_data, dict):
        processed_data = {}

    final_assessment = analysis_results.get(
        "final_assessment", {}
    )

    if not isinstance(final_assessment, dict):
        final_assessment = {}

    agent_results = analysis_results.get(
        "agent_results", {}
    )

    if not isinstance(agent_results, dict):
        agent_results = {}

    findings = get_findings(final_assessment)

    recommendations = get_recommendations(
        final_assessment
    )

    limitations = safe_list(
        final_assessment.get("limitations", [])
    )

    agent_summary = build_agent_summary(agent_results)

    chair_summary = build_chair_summary(
        final_assessment
    )

    report = {
        "report_title": "Security Assessment Report",

        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "assessment_status": analysis_results.get(
            "status", "unknown"
        ),

        "overall_risk": normalize_severity(
            final_assessment.get("overall_risk")
        ),

        "confidence": final_assessment.get(
            "confidence", "Unknown"
        ),

        "executive_summary": safe_text(
            final_assessment.get("executive_summary")
        ),

        "severity_summary": summarize_findings(
            findings
        ),

        "findings": findings,

        "recommendations": recommendations,

        "limitations": limitations,

        "agent_results": agent_summary,

        "chair_result": chair_summary,

        "request_count": analysis_results.get(
            "request_count",
            agent_results.get("request_count", 0)
        ),

        "request_limit": analysis_results.get(
            "request_limit",
            agent_results.get("request_limit", 3)
        ),

        "evidence_selection": analysis_results.get(
            "evidence_selection", {}
        ),

        "data_summary": {
            "procmon_rows": processed_data.get(
                "procmon_rows", 0
            ),
            "wireshark_rows": processed_data.get(
                "wireshark_rows", 0
            ),
            "procmon_original_rows": processed_data.get(
                "procmon_original_rows", 0
            ),
            "procmon_aggregated_rows": processed_data.get(
                "procmon_aggregated_rows", 0
            ),
            "total_tokens": processed_data.get(
                "total_tokens", 0
            )
        }
    }

    return report


# ==================================================
# MARKDOWN REPORT
# ==================================================

def generate_markdown_report(report):
    """Convert the report into readable Markdown."""

    lines = [
        "# Security Assessment Report",
        "",
        f"**Generated:** {report.get('generated_at', 'Unknown')}",
        f"**Status:** {report.get('assessment_status', 'Unknown')}",
        f"**Overall Risk:** {report.get('overall_risk', 'Unknown')}",
        f"**Confidence:** {report.get('confidence', 'Unknown')}",
        "",
        "## Executive Summary",
        "",
        safe_text(report.get("executive_summary")),
        "",
        "## Log Summary",
        ""
    ]

    data = report.get("data_summary", {})

    lines.extend([
        f"- Procmon processed records: {data.get('procmon_rows', 0)}",
        f"- Wireshark processed records: {data.get('wireshark_rows', 0)}",
        f"- Original Procmon records: {data.get('procmon_original_rows', 0)}",
        f"- Aggregated Procmon records: {data.get('procmon_aggregated_rows', 0)}",
        f"- Estimated processing tokens: {data.get('total_tokens', 0)}",
        "",
        "## Severity Summary",
        ""
    ])

    for severity, count in report.get(
        "severity_summary", {}
    ).items():

        lines.append(f"- **{severity}:** {count}")

    # ----------------------------------------------
    # FINDINGS
    # ----------------------------------------------

    lines.extend([
        "",
        "## Security Findings",
        ""
    ])

    findings = report.get("findings", [])

    if not findings:
        lines.append(
            "No consolidated security findings were returned."
        )

    else:
        for index, finding in enumerate(
            findings,
            start=1
        ):

            if not isinstance(finding, dict):
                continue

            lines.extend([
                f"### {index}. {safe_text(finding.get('title'))}",
                "",
                f"- **Severity:** {normalize_severity(finding.get('severity'))}",
                f"- **Confidence:** {safe_text(finding.get('confidence'))}",
                f"- **Category:** {safe_text(finding.get('category'))}",
                f"- **Description:** {safe_text(finding.get('description'))}",
                f"- **Evidence:** {safe_text(finding.get('evidence'))}",
                f"- **Impact:** {safe_text(finding.get('impact'))}",
                f"- **Interpretation:** {safe_text(finding.get('interpretation'))}",
                f"- **Recommendation:** {safe_text(finding.get('recommendation'))}",
                ""
            ])

    # ----------------------------------------------
    # RECOMMENDATIONS
    # ----------------------------------------------

    lines.extend([
        "## Recommendations",
        ""
    ])

    recommendations = report.get(
        "recommendations", []
    )

    if not recommendations:
        lines.append("No recommendations were returned.")

    else:
        for recommendation in recommendations:
            lines.append(
                f"- {safe_text(recommendation)}"
            )

    # ----------------------------------------------
    # AGENT STATUS AND DIAGNOSTICS
    # ----------------------------------------------

    lines.extend([
        "",
        "## Independent Agent Results",
        ""
    ])

    agents = report.get("agent_results", {})

    for name in ("groq", "openrouter"):

        agent = agents.get(name, {})

        if not isinstance(agent, dict):
            continue

        status = agent.get("status", "unknown")

        lines.extend([
            f"### {name.title()}",
            "",
            f"- **Status:** {status}",
            f"- **Risk:** {agent.get('overall_risk', 'UNKNOWN')}",
            f"- **Findings:** {agent.get('findings_count', 0)}",
            f"- **Estimated input tokens:** {agent.get('estimated_input_tokens', 'Unknown')}"
        ])

        if agent.get("error"):
            lines.append(
                f"- **Error:** {safe_text(agent['error'])}"
            )

        if agent.get("diagnostic_details"):
            lines.append(
                f"- **Diagnostic details:** {safe_text(agent['diagnostic_details'])}"
            )

        selection = agent.get("evidence_selection", {})

        if isinstance(selection, dict) and selection:
            lines.append(
                f"- **Evidence selection:** {safe_text(selection)}"
            )

        lines.append("")

    # ----------------------------------------------
    # GEMINI CHAIR
    # ----------------------------------------------

    chair = report.get("chair_result", {})

    lines.extend([
        "## Gemini Chair Assessment",
        "",
        f"- **Status:** {chair.get('status', 'unknown')}",
        f"- **Estimated input tokens:** {chair.get('estimated_input_tokens', 'Unknown')}"
    ])

    if chair.get("error"):
        lines.append(
            f"- **Error:** {safe_text(chair['error'])}"
        )

    if chair.get("diagnostic_details"):
        lines.append(
            f"- **Diagnostic details:** {safe_text(chair['diagnostic_details'])}"
        )

    # ----------------------------------------------
    # REQUEST COUNT
    # ----------------------------------------------

    lines.extend([
        "",
        "## Analysis Execution Details",
        "",
        f"- **Logical model requests:** {report.get('request_count', 0)} / {report.get('request_limit', 3)}",
        ""
    ])

    # ----------------------------------------------
    # LIMITATIONS
    # ----------------------------------------------

    limitations = report.get("limitations", [])

    if limitations:

        lines.extend([
            "## Assessment Limitations",
            ""
        ])

        for limitation in limitations:
            lines.append(
                f"- {safe_text(limitation)}"
            )

        lines.append("")

    lines.extend([
        "> This report is based on sanitised and potentially selected or aggregated log data. "
        "AI-generated findings require human verification against the original logs before action."
    ])

    return "\n".join(lines)


# ==================================================
# CSV FINDINGS EXPORT
# ==================================================

def generate_findings_csv(report):
    """Convert findings into a CSV DataFrame."""

    rows = []

    for finding in report.get("findings", []):

        if not isinstance(finding, dict):
            continue

        rows.append({
            "ID": safe_text(finding.get("id"), ""),
            "Title": safe_text(finding.get("title"), ""),
            "Severity": normalize_severity(
                finding.get("severity")
            ),
            "Confidence": safe_text(
                finding.get("confidence"), ""
            ),
            "Category": safe_text(
                finding.get("category"), ""
            ),
            "Description": safe_text(
                finding.get("description"), ""
            ),
            "Evidence": safe_text(
                finding.get("evidence"), ""
            ),
            "Impact": safe_text(
                finding.get("impact"), ""
            ),
            "Interpretation": safe_text(
                finding.get("interpretation"), ""
            ),
            "Recommendation": safe_text(
                finding.get("recommendation"), ""
            ),
            "Agent Agreement": safe_text(
                finding.get("agent_agreement"), ""
            )
        })

    return pd.DataFrame(rows)


# ==================================================
# JSON EXPORT
# ==================================================

def generate_json_report(report):
    """Convert report dictionary into JSON."""

    return json.dumps(
        report,
        indent=2,
        ensure_ascii=False,
        default=str
    )


# ==================================================
# SAVE REPORTS
# ==================================================

def save_reports(report, output_dir="reports"):
    """Save Markdown, JSON and CSV reports locally with unique filenames."""

    output_path = Path(output_dir)

    output_path.mkdir(
        parents=True,
        exist_ok=True
    )

    filenames = generate_unique_report_filenames()

    markdown_path = output_path / filenames["markdown"]
    json_path = output_path / filenames["json"]
    csv_path = output_path / filenames["csv"]

    markdown_path.write_text(
        generate_markdown_report(report),
        encoding="utf-8"
    )

    json_path.write_text(
        generate_json_report(report),
        encoding="utf-8"
    )

    generate_findings_csv(report).to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig"
    )

    return {
        "markdown": str(markdown_path),
        "json": str(json_path),
        "csv": str(csv_path)
    }