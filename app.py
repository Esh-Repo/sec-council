
"""
app.py

Multi-Agent Security Assessment Tool.

Workflow:
1. Upload Procmon and Wireshark CSV files.
2. Sanitise and aggregate locally.
3. Review sanitised data and token estimates.
4. Explicitly approve external AI processing.
5. Run Groq and OpenRouter independent analyses.
6. Run Gemini chair assessment.
7. Review and download reports.
"""

import time
import json
import hashlib

import pandas as pd
import streamlit as st

from data_processor import process_logs, validate_sanitized
from ai_engine import check_all_providers
from analyzer import analyze_logs

from reporter import (
    generate_report,
    generate_markdown_report,
    generate_json_report,
    generate_findings_csv
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Multi-Agent Security Assessment",
    page_icon="🔐",
    layout="wide"
)

st.title("🔐 Multi-Agent Security Assessment")

st.caption(
    "Analyse Procmon and Wireshark telemetry using two "
    "independent AI agents and a Gemini chair model."
)


# ============================================================
# SESSION STATE
# ============================================================

DEFAULT_STATE = {
    "processed_data": None,
    "approved": False,
    "analysis_results": None,
    "report": None,
    "processing_error": None,
    "analysis_error": None,
    "processing_elapsed": None,
    "analysis_elapsed": None,
    "provider_status": None,
    "upload_fingerprint": None,
    "analysis_running": False,
    "processing_running": False
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


def reset_assessment():
    """Clear previous assessment results."""

    for key, value in DEFAULT_STATE.items():
        st.session_state[key] = value


def clear_analysis_results():
    """Clear previous analysis without deleting processed data."""

    st.session_state.approved = False
    st.session_state.analysis_results = None
    st.session_state.report = None
    st.session_state.analysis_error = None
    st.session_state.analysis_elapsed = None
    st.session_state.provider_status = None
    st.session_state.analysis_running = False


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def format_elapsed(seconds):
    """Format elapsed seconds as minutes and seconds."""

    if seconds is None:
        return "Not available"

    try:
        seconds = max(0, int(seconds))
    except (TypeError, ValueError):
        return "Not available"

    minutes = seconds // 60
    remaining_seconds = seconds % 60

    return f"{minutes}m {remaining_seconds}s"


def safe_metric(value):
    """Format a number for display."""

    try:
        return f"{int(value):,}"
    except (TypeError, ValueError, OverflowError):
        return "0"


def safe_text(value, default="Not available"):
    """Return safe display text."""

    if value is None:
        return default

    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, default=str)

    text = str(value).strip()

    return text if text else default


def get_upload_fingerprint(procmon_file, wireshark_file):
    """
    Generate a fingerprint to detect changed uploads.

    This fingerprint is calculated locally and is not sent to
    external providers.
    """

    digest = hashlib.sha256()

    for uploaded_file in (procmon_file, wireshark_file):

        if uploaded_file is None:
            digest.update(b"missing")
            continue

        uploaded_file.seek(0)

        while True:
            chunk = uploaded_file.read(1024 * 1024)

            if not chunk:
                break

            digest.update(chunk)

        uploaded_file.seek(0)

    return digest.hexdigest()


def validate_processed_data(data):
    """Validate the expected processing output structure."""

    if not isinstance(data, dict):
        raise ValueError(
            "The data processor returned an invalid result."
        )

    required_keys = ("procmon", "wireshark")

    for key in required_keys:

        if key not in data:
            raise ValueError(
                f"Processed data is missing '{key}'."
            )

        if not isinstance(data[key], pd.DataFrame):
            raise ValueError(
                f"Processed '{key}' data is not a DataFrame."
            )

        if data[key].empty:
            raise ValueError(
                f"Processed '{key}' dataset is empty."
            )

    return True


def show_provider_status(provider_status):
    """Display local provider configuration status."""

    if not isinstance(provider_status, dict):
        st.error("Invalid provider configuration response.")
        return

    for provider, status in provider_status.items():

        if not isinstance(status, dict):
            st.error(f"{provider.title()}: Invalid status.")
            continue

        if status.get("status") == "configured":

            st.success(
                f"{provider.title()}: Configured "
                f"({status.get('model', 'Model not specified')})"
            )

        else:

            st.error(
                f"{provider.title()}: "
                f"{status.get('error', 'Configuration failed')}"
            )


def show_agent_result(agent_name, result):
    """Display an agent result and useful failure diagnostics."""

    st.markdown(f"**{agent_name}**")

    if not isinstance(result, dict):
        st.error("No valid agent result was returned.")
        return

    if result.get("status") == "success":

        st.success("Analysis successful")

        st.write(
            safe_text(
                result.get("summary"),
                "No summary returned."
            )
        )

        st.caption(
            "Estimated input tokens: "
            + safe_metric(
                result.get("estimated_input_tokens", 0)
            )
        )

        if result.get("model"):
            st.caption(f"Model: {result['model']}")

    else:

        st.error(
            safe_text(
                result.get("error"),
                f"{agent_name} failed."
            )
        )

        diagnostic = result.get("diagnostic_details")

        if diagnostic:

            with st.expander(
                f"{agent_name} diagnostic details"
            ):

                st.code(
                    safe_text(diagnostic),
                    language="text"
                )

        raw_response = result.get("raw_response")

        if raw_response:

            with st.expander(
                f"{agent_name} raw model response"
            ):

                st.text(
                    safe_text(raw_response)
                )


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("Assessment Workflow")

    st.markdown("""
    1. Upload CSV files
    2. Sanitise and aggregate locally
    3. Review cleaned data
    4. Approve external AI processing
    5. Run Groq and OpenRouter
    6. Run Gemini chair assessment
    7. Review and download reports
    """)

    st.divider()

    st.subheader("AI Request Plan")

    st.markdown("""
    - Groq: 1 logical request
    - OpenRouter: 1 logical request
    - Gemini: 1 logical request

    **Maximum: 3 logical requests**

    HTTP retries, if enabled, may increase the actual number
    of network attempts.
    """)

    st.divider()

    if st.button(
        "Reset Assessment",
        use_container_width=True
    ):

        reset_assessment()
        st.rerun()


# ============================================================
# STEP 1: UPLOAD FILES
# ============================================================

st.header("1. Upload Security Logs")

col1, col2 = st.columns(2)

with col1:

    procmon_file = st.file_uploader(
        "Upload Procmon CSV",
        type=["csv"],
        key="procmon_upload"
    )

with col2:

    wireshark_file = st.file_uploader(
        "Upload Wireshark CSV",
        type=["csv"],
        key="wireshark_upload"
    )


# ============================================================
# DETECT CHANGED UPLOADS
# ============================================================

if procmon_file and wireshark_file:

    try:

        current_fingerprint = get_upload_fingerprint(
            procmon_file,
            wireshark_file
        )

        previous_fingerprint = st.session_state.upload_fingerprint

        if (
            previous_fingerprint is not None
            and current_fingerprint != previous_fingerprint
        ):

            reset_assessment()

        st.session_state.upload_fingerprint = current_fingerprint

    except Exception as error:

        st.error(
            f"Could not validate uploaded files: {error}"
        )

else:

    if st.session_state.upload_fingerprint is not None:
        reset_assessment()


# ============================================================
# STEP 2: PROCESS AND SANITISE
# ============================================================

if st.button(
    "Process and Sanitise Logs",
    type="primary",
    disabled=(
        not (procmon_file and wireshark_file)
        or st.session_state.processing_running
    )
):

    reset_assessment()

    st.session_state.processing_running = True

    progress_bar = st.progress(0)

    status_text = st.empty()

    elapsed_text = st.empty()

    processing_start = time.perf_counter()

    def processing_progress(progress, message):

        progress = max(
            0.0,
            min(1.0, float(progress))
        )

        progress_bar.progress(
            int(progress * 100)
        )

        status_text.info(str(message))

        elapsed = (
            time.perf_counter() - processing_start
        )

        elapsed_text.caption(
            f"Processing time: {format_elapsed(elapsed)}"
        )

    try:

        status_text.info(
            "Starting local sanitisation and processing..."
        )

        # All preprocessing happens locally.
        processed_data = process_logs(
            procmon_file,
            wireshark_file,
            progress_callback=processing_progress
        )

        validate_processed_data(processed_data)

        processing_progress(
            0.90,
            "Performing final sensitive-data validation..."
        )

        # Final validation before approval.
        procmon_valid = validate_sanitized(
            processed_data["procmon"]
        )

        wireshark_valid = validate_sanitized(
            processed_data["wireshark"]
        )

        if not procmon_valid or not wireshark_valid:

            raise ValueError(
                "Sensitive information may remain in the "
                "processed data. External AI analysis has "
                "been blocked. Review the sanitisation logic."
            )

        st.session_state.processed_data = processed_data

        st.session_state.approved = False

        st.session_state.analysis_results = None

        st.session_state.report = None

        st.session_state.processing_error = None

        st.session_state.analysis_error = None

        st.session_state.processing_elapsed = (
            time.perf_counter() - processing_start
        )

        progress_bar.progress(100)

        status_text.success(
            "Local processing and configured validation checks completed."
        )

        elapsed_text.caption(
            "Processing time: "
            + format_elapsed(
                st.session_state.processing_elapsed
            )
        )

    except Exception as error:

        st.session_state.processing_error = str(error)

        st.session_state.processed_data = None

        st.session_state.approved = False

        progress_bar.progress(0)

        status_text.error(
            f"Processing failed: {error}"
        )

    finally:

        st.session_state.processing_running = False


if st.session_state.processing_error:

    st.error(
        st.session_state.processing_error
    )


# ============================================================
# STEP 3: DISPLAY SANITISED DATA
# ============================================================

processed_data = st.session_state.processed_data

if processed_data is not None:

    st.divider()

    st.header("2. Review Sanitised Data")

    st.warning(
        "Your original uploaded files are not sent directly to "
        "the AI providers. Review the sanitised data carefully. "
        "Pseudonymisation does not guarantee complete anonymity."
    )

    # --------------------------------------------------------
    # PROCESSING STATISTICS
    # --------------------------------------------------------

    st.subheader("Processing Statistics")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Procmon Records",
        safe_metric(
            processed_data.get("procmon_rows", 0)
        )
    )

    col2.metric(
        "Wireshark Records",
        safe_metric(
            processed_data.get("wireshark_rows", 0)
        )
    )

    col3.metric(
        "Estimated Total Tokens",
        safe_metric(
            processed_data.get("total_tokens", 0)
        )
    )

    col4.metric(
        "Processing Time",
        format_elapsed(
            st.session_state.processing_elapsed
        )
    )

    # --------------------------------------------------------
    # AGGREGATION STATISTICS
    # --------------------------------------------------------

    st.subheader("Procmon Aggregation")

    original_rows = processed_data.get(
        "procmon_original_rows",
        processed_data.get("procmon_rows", 0)
    )

    aggregated_rows = processed_data.get(
        "procmon_aggregated_rows",
        processed_data.get("procmon_rows", 0)
    )

    reduced_rows = processed_data.get(
        "procmon_rows_reduced",
        0
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Original Procmon Records",
        safe_metric(original_rows)
    )

    col2.metric(
        "Records After Aggregation",
        safe_metric(aggregated_rows)
    )

    col3.metric(
        "Records Reduced",
        safe_metric(reduced_rows)
    )

    try:

        original_count = int(original_rows)
        reduced_count = int(reduced_rows)

        if original_count > 0:

            reduction_percentage = (
                reduced_count / original_count
            ) * 100

            st.progress(
                max(
                    0.0,
                    min(1.0, reduction_percentage / 100)
                )
            )

            st.caption(
                f"Procmon record reduction: "
                f"{reduction_percentage:.1f}%"
            )

    except (TypeError, ValueError):
        st.caption("Aggregation percentage unavailable.")

    # --------------------------------------------------------
    # TOKEN ESTIMATES
    # --------------------------------------------------------

    st.subheader("Estimated Token Usage")

    token_col1, token_col2, token_col3 = st.columns(3)

    token_col1.metric(
        "Procmon Tokens",
        safe_metric(
            processed_data.get("procmon_tokens", 0)
        )
    )

    token_col2.metric(
        "Wireshark Tokens",
        safe_metric(
            processed_data.get("wireshark_tokens", 0)
        )
    )

    token_col3.metric(
        "Combined Data Tokens",
        safe_metric(
            processed_data.get("total_tokens", 0)
        )
    )

    st.caption(
        "These are local data estimates. The analyser separately "
        "checks the complete prompts, including system instructions, "
        "against its application-level input budgets before sending."
    )

    # --------------------------------------------------------
    # SANITISED PROCMON PREVIEW
    # --------------------------------------------------------

    st.subheader("Sanitised Procmon Data")

    procmon_df = processed_data["procmon"]

    st.dataframe(
        procmon_df.head(100),
        use_container_width=True,
        height=300
    )

    # --------------------------------------------------------
    # SANITISED WIRESHARK PREVIEW
    # --------------------------------------------------------

    st.subheader("Sanitised Wireshark Data")

    wireshark_df = processed_data["wireshark"]

    st.dataframe(
        wireshark_df.head(100),
        use_container_width=True,
        height=300
    )

    st.caption(
        "Only the first 100 records of each dataset are displayed. "
        "The analyser uses the complete processed datasets."
    )

    # --------------------------------------------------------
    # FULL DATA REVIEW
    # --------------------------------------------------------

    with st.expander("View complete sanitised datasets"):

        st.write("Complete Procmon dataset")

        st.dataframe(
            procmon_df,
            use_container_width=True,
            height=400
        )

        st.write("Complete Wireshark dataset")

        st.dataframe(
            wireshark_df,
            use_container_width=True,
            height=400
        )


# ============================================================
# STEP 4: EXPLICIT USER APPROVAL
# ============================================================

if processed_data is not None:

    st.divider()

    st.header("3. Approve External AI Analysis")

    st.warning("""
    **Privacy notice**

    Approving this step sends sanitised log data to the configured
    Groq, OpenRouter and Gemini APIs.

    - Sanitisation and aggregation occur locally.
    - Pseudonymisation does not guarantee complete anonymity.
    - Review the sanitised data before approval.
    - Review each provider's data-handling and retention terms.
    - Do not send data you are not authorised to share.
    """)

    approval = st.checkbox(
        "I have reviewed the sanitised datasets and approve "
        "sending them to the configured external AI providers.",
        key="approval_checkbox"
    )

    if st.button(
        "Approve and Continue",
        disabled=not approval
    ):

        st.session_state.approved = True

        st.session_state.analysis_results = None

        st.session_state.report = None

        st.session_state.analysis_error = None

        st.success(
            "Approval confirmed. AI analysis is now enabled."
        )

    if st.session_state.approved:

        st.success(
            "External AI processing approved."
        )


# ============================================================
# STEP 5: CHECK PROVIDER CONFIGURATION
# ============================================================

if processed_data is not None and st.session_state.approved:

    st.divider()

    st.header("4. Check AI Provider Configuration")

    st.caption(
        "This check validates local API-key and model configuration. "
        "It does not send test requests to the providers."
    )

    if st.button("Check Provider Configuration"):

        try:

            provider_status = check_all_providers()

            st.session_state.provider_status = provider_status

        except Exception as error:

            st.session_state.provider_status = None

            st.error(
                f"Provider configuration check failed: {error}"
            )

    if st.session_state.provider_status:

        show_provider_status(
            st.session_state.provider_status
        )


# ============================================================
# STEP 6: RUN MULTI-AGENT ANALYSIS
# ============================================================

if processed_data is not None and st.session_state.approved:

    st.divider()

    st.header("5. Run Multi-Agent Security Analysis")

    st.info("""
    **Analysis plan**

    1. Groq performs one independent security analysis.
    2. OpenRouter performs one independent security analysis.
    3. Gemini compares the results and creates the final assessment.

    The analyser checks its prompt token budgets before making
    external requests. Oversized inputs should be rejected rather
    than silently truncated.
    """)

    if st.button(
        "Start Security Assessment",
        type="primary",
        disabled=st.session_state.analysis_running
    ):

        st.session_state.analysis_running = True

        st.session_state.analysis_results = None

        st.session_state.report = None

        st.session_state.analysis_error = None

        progress_bar = st.progress(0)

        status_text = st.empty()

        elapsed_text = st.empty()

        request_text = st.empty()

        analysis_start = time.perf_counter()

        def analysis_progress(progress, message):

            progress = max(
                0.0,
                min(1.0, float(progress))
            )

            progress_bar.progress(
                int(progress * 100)
            )

            status_text.info(str(message))

            elapsed = (
                time.perf_counter() - analysis_start
            )

            elapsed_text.caption(
                f"Elapsed time: {format_elapsed(elapsed)}"
            )

        request_text.caption(
            "Logical model requests: 0 / 3"
        )

        try:

            results = analyze_logs(
                processed_data,
                progress_callback=analysis_progress
            )

            if not isinstance(results, dict):
                raise ValueError(
                    "The analyser returned an invalid result."
                )

            st.session_state.analysis_results = results

            request_count = results.get(
                "request_count",
                0
            )

            request_limit = results.get(
                "request_limit",
                3
            )

            request_text.caption(
                f"Logical model requests: "
                f"{request_count} / {request_limit}"
            )

            status_text.info(
                "Generating assessment reports..."
            )

            report = generate_report(
                analysis_results=results,
                processed_data=processed_data
            )

            if not isinstance(report, dict):
                raise ValueError(
                    "The reporter returned an invalid report."
                )

            st.session_state.report = report

            st.session_state.analysis_elapsed = (
                time.perf_counter() - analysis_start
            )

            progress_bar.progress(100)

            elapsed_text.caption(
                "Total analysis time: "
                + format_elapsed(
                    st.session_state.analysis_elapsed
                )
            )

            if results.get("status") == "completed":

                status_text.success(
                    "Security assessment completed."
                )

            else:

                status_text.warning(
                    "Assessment completed partially. "
                    "Review agent and Gemini errors below."
                )

        except Exception as error:

            st.session_state.analysis_error = str(error)

            status_text.error(
                f"Analysis failed: {error}"
            )

        finally:

            st.session_state.analysis_running = False


if st.session_state.analysis_error:

    st.error(
        st.session_state.analysis_error
    )


# ============================================================
# STEP 7: DISPLAY ANALYSIS EXECUTION DETAILS
# ============================================================

analysis_results = st.session_state.analysis_results

if analysis_results is not None:

    st.divider()

    st.header("6. Analysis Execution Details")

    request_count = analysis_results.get(
        "request_count",
        0
    )

    request_limit = analysis_results.get(
        "request_limit",
        3
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Logical Requests",
        f"{request_count} / {request_limit}"
    )

    col2.metric(
        "Analysis Time",
        format_elapsed(
            st.session_state.analysis_elapsed
        )
    )

    col3.metric(
        "Analysis Status",
        safe_text(
            analysis_results.get("status"),
            "Unknown"
        ).title()
    )

    agent_results = analysis_results.get(
        "agent_results",
        {}
    )

    if not isinstance(agent_results, dict):
        agent_results = {}

    st.subheader("Independent Agent Results")

    groq_result = agent_results.get("groq") or {}

    openrouter_result = agent_results.get("openrouter") or {}

    agent_col1, agent_col2 = st.columns(2)

    with agent_col1:
        show_agent_result(
            "Groq Analyst",
            groq_result
        )

    with agent_col2:
        show_agent_result(
            "OpenRouter Analyst",
            openrouter_result
        )

    st.subheader("Gemini Chair")

    final_assessment = analysis_results.get(
        "final_assessment",
        {}
    )

    if not isinstance(final_assessment, dict):
        final_assessment = {}

    if final_assessment.get("status") == "success":

        st.success("Gemini consolidation successful")

        st.caption(
            "Estimated input tokens: "
            + safe_metric(
                final_assessment.get(
                    "estimated_input_tokens",
                    0
                )
            )
        )

        if final_assessment.get("summary"):
            st.write(final_assessment["summary"])

    else:

        st.error(
            safe_text(
                final_assessment.get("error"),
                "Gemini consolidation failed."
            )
        )

        diagnostic = final_assessment.get(
            "diagnostic_details"
        )

        if diagnostic:

            with st.expander("Gemini diagnostic details"):

                st.code(
                    safe_text(diagnostic),
                    language="text"
                )

        raw_response = final_assessment.get("raw_response")

        if raw_response:

            with st.expander("Gemini raw model response"):

                st.text(
                    safe_text(raw_response)
                )

        st.info(
            "Independent agent results remain available for review."
        )


# ============================================================
# STEP 8: DISPLAY FINAL ASSESSMENT
# ============================================================

report = st.session_state.report

if report is not None:

    st.divider()

    st.header("7. Consolidated Security Assessment")

    # --------------------------------------------------------
    # OVERALL RISK
    # --------------------------------------------------------

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Overall Risk",
        safe_text(
            report.get("overall_risk"),
            "Unknown"
        )
    )

    col2.metric(
        "Total Findings",
        safe_metric(
            len(report.get("findings", []))
        )
    )

    col3.metric(
        "Analysis Status",
        safe_text(
            analysis_results.get("status")
            if analysis_results else None,
            "Unknown"
        ).title()
    )

    # --------------------------------------------------------
    # EXECUTIVE SUMMARY
    # --------------------------------------------------------

    st.subheader("Executive Summary")

    st.write(
        safe_text(
            report.get("executive_summary"),
            "No executive summary available."
        )
    )

    # --------------------------------------------------------
    # SEVERITY SUMMARY
    # --------------------------------------------------------

    st.subheader("Finding Severity")

    severity_summary = report.get(
        "severity_summary",
        {}
    )

    if isinstance(severity_summary, dict) and severity_summary:

        severity_df = pd.DataFrame(
            list(severity_summary.items()),
            columns=["Severity", "Count"]
        )

        st.bar_chart(
            severity_df.set_index("Severity")
        )

    else:

        st.info(
            "No severity summary is available."
        )

    # --------------------------------------------------------
    # SECURITY FINDINGS
    # --------------------------------------------------------

    st.subheader("Security Findings")

    findings = report.get(
        "findings",
        []
    )

    if not isinstance(findings, list):
        findings = []

    if findings:

        for index, finding in enumerate(
            findings,
            start=1
        ):

            if not isinstance(finding, dict):
                continue

            title = safe_text(
                finding.get("title"),
                f"Finding {index}"
            )

            severity = safe_text(
                finding.get("severity"),
                "Unknown"
            )

            confidence = safe_text(
                finding.get("confidence"),
                "Unknown"
            )

            with st.expander(
                f"{index}. {title} — {severity}",
                expanded=index == 1
            ):

                st.markdown("**Description**")

                st.write(
                    safe_text(
                        finding.get("description"),
                        "Not provided."
                    )
                )

                st.markdown("**Severity**")

                st.write(severity)

                st.markdown("**Confidence**")

                st.write(confidence)

                st.markdown("**Category**")

                st.write(
                    safe_text(
                        finding.get("category"),
                        "Not provided."
                    )
                )

                st.markdown("**Evidence**")

                evidence = finding.get(
                    "evidence",
                    []
                )

                if isinstance(evidence, (list, dict)):
                    st.json(evidence)
                else:
                    st.write(evidence)

                st.markdown("**Impact**")

                st.write(
                    safe_text(
                        finding.get(
                            "impact",
                            finding.get("interpretation")
                        ),
                        "Not provided."
                    )
                )

                st.markdown("**Recommendation**")

                st.write(
                    safe_text(
                        finding.get("recommendation"),
                        "Not provided."
                    )
                )

                if finding.get("agent_agreement"):

                    st.markdown("**Agent Agreement**")

                    st.write(
                        safe_text(
                            finding["agent_agreement"]
                        )
                    )

    else:

        st.info(
            "No consolidated security findings were returned."
        )

    # --------------------------------------------------------
    # RECOMMENDATIONS
    # --------------------------------------------------------

    st.subheader("Recommendations")

    recommendations = report.get(
        "recommendations",
        []
    )

    if isinstance(recommendations, list) and recommendations:

        for recommendation in recommendations:

            st.markdown(
                f"- {safe_text(recommendation)}"
            )

    else:

        st.info(
            "No recommendations available."
        )

    # --------------------------------------------------------
    # LIMITATIONS
    # --------------------------------------------------------

    limitations = report.get(
        "limitations",
        []
    )

    if isinstance(limitations, list) and limitations:

        st.subheader("Assessment Limitations")

        for limitation in limitations:

            st.markdown(
                f"- {safe_text(limitation)}"
            )


# ============================================================
# STEP 9: DOWNLOAD REPORTS
# ============================================================

if report is not None:

    st.divider()

    st.header("8. Download Assessment Reports")

    try:

        markdown_report = generate_markdown_report(
            report
        )

        json_report = generate_json_report(
            report
        )

        csv_report = generate_findings_csv(
            report
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            st.download_button(
                "Download Markdown",
                data=markdown_report,
                file_name="security_assessment.md",
                mime="text/markdown",
                use_container_width=True
            )

        with col2:

            st.download_button(
                "Download JSON",
                data=json_report,
                file_name="security_assessment.json",
                mime="application/json",
                use_container_width=True
            )

        with col3:

            st.download_button(
                "Download Findings CSV",
                data=csv_report.to_csv(index=False),
                file_name="security_findings.csv",
                mime="text/csv",
                use_container_width=True
            )

    except Exception as error:

        st.error(
            f"Could not generate report downloads: {error}"
        )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Multi-Agent Security Assessment Tool | "
    "Sanitisation is performed locally. "
    "AI-generated findings require human verification."
)
