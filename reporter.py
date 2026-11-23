
import json
import pandas as pd
from datetime import datetime, timezone
from pathlib import Path


# --------------------------------------------------
# REPORT HELPERS
# --------------------------------------------------

def safe_text(value, default="Not provided"):
    """Convert values safely into readable text."""
    if value is None or value == "":
        return default

    if isinstance(value, (dict, list)):
        return json.dumps(value, indent=2, ensure_ascii=False)

    return str(value)


def get_findings(assessment):
    """Extract findings from the final Gemini assessment."""

    if not isinstance(assessment, dict):
        return []

    findings = assessment.get("findings", [])

    if not isinstance(findings, list):
        return []

    return findings


def normalize_severity(value):
    """Normalize severity labels."""

    severity = str(value or "Unknown").strip().lower()

    allowed = {
        "critical": "Critical",
        "high": "High",
        "medium": "Medium",
        "low": "Low",
        "informational": "Informational",
        "info": "Informational"
    }

    return allowed.get(severity, "Unknown")


# --------------------------------------------------
# FINDING SUMMARY
# --------------------------------------------------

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


# --------------------------------------------------
# BUILD CONSOLIDATED REPORT
# --------------------------------------------------

def generate_report(analysis_results, processed_data=None):
    """
    Generate a consolidated security assessment.

    Parameters:
        analysis_results: Output from analyze_logs()
        processed_data: Optional output from process_logs()

    Returns:
        Dictionary containing the report.
    """

    if not isinstance(analysis_results, dict):
        raise ValueError("Invalid analysis results.")

    final_assessment = analysis_results.get(
        "final_assessment", {}
    )

    findings = get_findings(final_assessment)

    severity_summary = summarize_findings(findings)

    report = {
        "report_title": "Security Assessment Report",
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "assessment_status": analysis_results.get(
            "status", "unknown"
        ),

        "executive_summary": safe_text(
            final_assessment.get("executive_summary")
        ),

        "overall_risk": normalize_severity(
            final_assessment.get("overall_risk")
        ),

        "severity_summary": severity_summary,

        "findings": findings,

        "recommendations": final_assessment.get(
            "recommendations", []
        ),

        "agent_results": analysis_results.get(
            "agent_results", {}
        ),

        "data_summary": {
            "procmon_rows": (
                processed_data.get("procmon_rows", 0)
                if processed_data else 0
            ),
            "wireshark_rows": (
                processed_data.get("wireshark_rows", 0)
                if processed_data else 0
            )
        }
    }

    return report


# --------------------------------------------------
# MARKDOWN REPORT
# --------------------------------------------------

def generate_markdown_report(report):
    """Convert the consolidated report into Markdown."""

    lines = []

    lines.append("# Security Assessment Report")
    lines.append("")
    lines.append(
        f"**Generated:** {report['generated_at']}"
    )
    lines.append(
        f"**Status:** {report['assessment_status']}"
    )
    lines.append(
        f"**Overall Risk:** {report['overall_risk']}"
    )

    lines.append("")
    lines.append("## Executive Summary")
    lines.append("")
    lines.append(
        safe_text(report.get("executive_summary"))
    )

    lines.append("")
    lines.append("## Log Summary")
    lines.append("")

    data_summary = report.get("data_summary", {})

    lines.append(
        f"- Procmon records: {data_summary.get('procmon_rows', 0)}"
    )
    lines.append(
        f"- Wireshark records: {data_summary.get('wireshark_rows', 0)}"
    )

    lines.append("")
    lines.append("## Severity Summary")
    lines.append("")

    for severity, count in report["severity_summary"].items():
        lines.append(f"- **{severity}:** {count}")

    lines.append("")
    lines.append("## Security Findings")
    lines.append("")

    if not report["findings"]:
        lines.append("No findings were returned by the analysis.")
    else:
        for index, finding in enumerate(
            report["findings"], start=1
        ):
            lines.append(
                f"### {index}. {safe_text(finding.get('title'))}"
            )

            lines.append(
                f"- **Severity:** "
                f"{normalize_severity(finding.get('severity'))}"
            )

            lines.append(
                f"- **Confidence:** "
                f"{safe_text(finding.get('confidence'))}"
            )

            lines.append(
                f"- **Description:** "
                f"{safe_text(finding.get('description'))}"
            )

            lines.append(
                f"- **Evidence:** "
                f"{safe_text(finding.get('evidence'))}"
            )

            lines.append(
                f"- **Impact:** "
                f"{safe_text(finding.get('impact'))}"
            )

            lines.append("")

    lines.append("## Recommendations")
    lines.append("")

    recommendations = report.get("recommendations", [])

    if not recommendations:
        lines.append("No recommendations were returned.")
    else:
        for recommendation in recommendations:
            lines.append(
                f"- {safe_text(recommendation)}"
            )

    lines.append("")
    lines.append("## Agent Analysis Status")
    lines.append("")

    agent_results = report.get("agent_results", {})

    for agent_name, agent_data in agent_results.items():
        if isinstance(agent_data, dict):
            lines.append(
                f"- **{agent_name}:** "
                f"{agent_data.get('successful_chunks', 0)} "
                f"successful chunks"
            )

    lines.append("")
    lines.append(
        "> This report is based on the sanitised log data "
        "provided for analysis. Findings should be validated "
        "against the original logs before taking action."
    )

    return "\n".join(lines)


# --------------------------------------------------
# CSV FINDINGS EXPORT
# --------------------------------------------------

def generate_findings_csv(report):
    """Convert findings into a CSV-compatible DataFrame."""

    rows = []

    for finding in report.get("findings", []):
        rows.append({
            "Title": finding.get("title", ""),
            "Severity": normalize_severity(
                finding.get("severity")
            ),
            "Confidence": finding.get("confidence", ""),
            "Description": finding.get("description", ""),
            "Evidence": safe_text(
                finding.get("evidence"), ""
            ),
            "Impact": finding.get("impact", ""),
            "Recommendation": safe_text(
                finding.get("recommendation"), ""
            )
        })

    return pd.DataFrame(rows)


# --------------------------------------------------
# JSON EXPORT
# --------------------------------------------------

def generate_json_report(report):
    """Convert report dictionary into JSON."""

    return json.dumps(
        report,
        indent=2,
        ensure_ascii=False,
        default=str
    )


# --------------------------------------------------
# SAVE REPORTS
# --------------------------------------------------

def save_reports(report, output_dir="reports"):
    """
    Save Markdown, JSON and CSV reports locally.

    Returns:
        Dictionary containing generated file paths.
    """

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S")

    markdown_path = output_path / (
        f"security_report_{timestamp}.md"
    )

    json_path = output_path / (
        f"security_report_{timestamp}.json"
    )

    csv_path = output_path / (
        f"security_findings_{timestamp}.csv"
    )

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
        index=False
    )

    return {
        "markdown": str(markdown_path),
        "json": str(json_path),
        "csv": str(csv_path)
    }
