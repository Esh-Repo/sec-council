
import streamlit as st
import pandas as pd

from data_processor import process_logs, validate_sanitized
from ai_engine import check_all_providers
from analyzer import analyze_logs
from reporter import (
    generate_report,
    generate_markdown_report,
    generate_json_report,
    generate_findings_csv
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Multi-Agent Security Assessment",
    page_icon="🔐",
    layout="wide"
)

st.title("🔐 Multi-Agent Security Assessment")
st.caption(
    "Analyse Procmon and Wireshark logs using independent AI agents "
    "and a Gemini chair model."
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

DEFAULT_STATE = {
    "processed_data": None,
    "approved": False,
    "analysis_results": None,
    "report": None,
    "processing_error": None
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


def reset_assessment():
    """Clear previous assessment results."""

    for key, value in DEFAULT_STATE.items():
        st.session_state[key] = value


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.header("Assessment Workflow")

    st.markdown("""
    1. Upload CSV files
    2. Sanitise sensitive information
    3. Review cleaned data
    4. Approve AI analysis
    5. Run independent agents
    6. Review final assessment
    7. Download reports
    """)

    st.divider()

    if st.button("Reset Assessment", use_container_width=True):
        reset_assessment()
        st.rerun()


# --------------------------------------------------
# STEP 1: UPLOAD FILES
# --------------------------------------------------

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


if st.button(
    "Process and Sanitise Logs",
    type="primary",
    disabled=not (procmon_file and wireshark_file)
):

    reset_assessment()

    try:
        with st.spinner("Sanitising and processing log files..."):

            processed_data = process_logs(
                procmon_file,
                wireshark_file
            )

            # Validate both datasets before displaying approval.
            procmon_valid = validate_sanitized(
                processed_data["procmon"]
            )

            wireshark_valid = validate_sanitized(
                processed_data["wireshark"]
            )

            if not procmon_valid or not wireshark_valid:
                raise ValueError(
                    "Sensitive information may remain in the "
                    "processed data. AI analysis has been blocked."
                )

            st.session_state.processed_data = processed_data
            st.session_state.approved = False
            st.session_state.analysis_results = None
            st.session_state.report = None

        st.success("Logs processed and passed the configured validation checks.")

    except Exception as error:
        st.session_state.processing_error = str(error)
        st.error(f"Processing failed: {error}")


if st.session_state.processing_error:
    st.error(st.session_state.processing_error)


# --------------------------------------------------
# STEP 2: DISPLAY CLEANED DATA
# --------------------------------------------------

processed_data = st.session_state.processed_data

if processed_data is not None:

    st.divider()
    st.header("2. Review Sanitised Data")

    st.warning(
        "The original uploaded files remain separate from the "
        "sanitised data. Review the cleaned data carefully before "
        "approving external AI processing."
    )

    # Summary metrics
    metric1, metric2, metric3, metric4 = st.columns(4)

    metric1.metric(
        "Procmon Records",
        processed_data.get("procmon_rows", 0)
    )

    metric2.metric(
        "Wireshark Records",
        processed_data.get("wireshark_rows", 0)
    )

    metric3.metric(
        "Procmon Chunks",
        processed_data.get("procmon_chunk_count", 0)
    )

    metric4.metric(
        "Wireshark Chunks",
        processed_data.get("wireshark_chunk_count", 0)
    )

    # Procmon preview
    st.subheader("Sanitised Procmon Data")

    procmon_df = processed_data["procmon"]

    st.dataframe(
        procmon_df.head(100),
        use_container_width=True,
        height=300
    )

    # Wireshark preview
    st.subheader("Sanitised Wireshark Data")

    wireshark_df = processed_data["wireshark"]

    st.dataframe(
        wireshark_df.head(100),
        use_container_width=True,
        height=300
    )

    st.caption(
        "Only the first 100 rows of each dataset are displayed. "
        "The analysis uses the processed datasets."
    )

    # --------------------------------------------------
    # STEP 3: USER APPROVAL
    # --------------------------------------------------

    st.divider()
    st.header("3. Approve AI Analysis")

    st.warning(
        "Approving this step sends the sanitised log data to "
        "Groq, OpenRouter and Gemini through their APIs. "
        "Pseudonymisation does not guarantee complete anonymity. "
        "Review the providers' data-handling terms before proceeding."
    )

    approval = st.checkbox(
        "I have reviewed the sanitised data and approve sending "
        "it to the configured AI providers.",
        key="approval_checkbox"
    )

    if st.button(
        "Approve and Continue",
        disabled=not approval
    ):
        st.session_state.approved = True
        st.success("AI analysis approved.")

    if st.session_state.approved:
        st.success("Approval confirmed. You can now run the analysis.")


# --------------------------------------------------
# STEP 4: CHECK API PROVIDERS
# --------------------------------------------------

if processed_data is not None and st.session_state.approved:

    st.divider()
    st.header("4. Check AI Provider Connections")

    if st.button("Check API Connections"):

        try:
            with st.spinner("Checking AI providers..."):

                provider_status = check_all_providers()

            for provider, status in provider_status.items():

                if status:
                    st.success(f"{provider}: Connected")
                else:
                    st.error(f"{provider}: Connection failed")

        except Exception as error:
            st.error(f"Provider check failed: {error}")


# --------------------------------------------------
# STEP 5: RUN MULTI-AGENT ANALYSIS
# --------------------------------------------------

if processed_data is not None and st.session_state.approved:

    st.divider()
    st.header("5. Run Security Analysis")

    st.info("""
    **Analysis process**

    - Groq: Analyses process and endpoint activity.
    - OpenRouter: Analyses network activity and suspicious connections.
    - Gemini: Compares both agents' findings and produces the final assessment.
    """)

    if st.button(
        "Start Security Assessment",
        type="primary"
    ):

        progress_bar = st.progress(0)
        status_text = st.empty()

        def update_progress(progress, message):
            progress_bar.progress(
                max(0, min(100, int(progress * 100)))
            )
            status_text.info(message)

        try:
            with st.spinner("Running AI security analysis..."):

                results = analyze_logs(
                    processed_data,
                    progress_callback=update_progress
                )

                st.session_state.analysis_results = results

                report = generate_report(
                    analysis_results=results,
                    processed_data=processed_data
                )

                st.session_state.report = report

            progress_bar.progress(100)

            if results.get("status") == "completed":
                st.success("Security assessment completed.")
            else:
                st.warning(
                    "Assessment completed partially. "
                    "Some AI analysis steps may have failed."
                )

        except Exception as error:
            st.error(f"Analysis failed: {error}")


# --------------------------------------------------
# STEP 6: DISPLAY RESULTS
# --------------------------------------------------

report = st.session_state.report

if report is not None:

    st.divider()
    st.header("6. Consolidated Security Assessment")

    # Overall assessment
    col1, col2 = st.columns(2)

    col1.metric(
        "Overall Risk",
        report.get("overall_risk", "Unknown")
    )

    col2.metric(
        "Total Findings",
        len(report.get("findings", []))
    )

    st.subheader("Executive Summary")

    st.write(
        report.get(
            "executive_summary",
            "No executive summary available."
        )
    )

    # Severity summary
    st.subheader("Finding Severity")

    severity_summary = report.get(
        "severity_summary", {}
    )

    severity_df = pd.DataFrame(
        list(severity_summary.items()),
        columns=["Severity", "Count"]
    )

    st.bar_chart(
        severity_df.set_index("Severity")
    )

    # Findings
    st.subheader("Security Findings")

    findings = report.get("findings", [])

    if findings:

        for index, finding in enumerate(findings, start=1):

            title = finding.get(
                "title",
                f"Finding {index}"
            )

            severity = finding.get(
                "severity",
                "Unknown"
            )

            with st.expander(
                f"{index}. {title} — {severity}",
                expanded=index == 1
            ):

                st.write(
                    "**Description:**",
                    finding.get("description", "Not provided")
                )

                st.write(
                    "**Severity:**",
                    severity
                )

                st.write(
                    "**Confidence:**",
                    finding.get("confidence", "Not provided")
                )

                st.write(
                    "**Evidence:**",
                    finding.get("evidence", "Not provided")
                )

                st.write(
                    "**Impact:**",
                    finding.get("impact", "Not provided")
                )

                st.write(
                    "**Recommendation:**",
                    finding.get("recommendation", "Not provided")
                )

    else:
        st.info("No security findings were returned.")

    # Recommendations
    st.subheader("Recommendations")

    recommendations = report.get(
        "recommendations", []
    )

    if recommendations:
        for recommendation in recommendations:
            st.markdown(f"- {recommendation}")
    else:
        st.info("No recommendations available.")


# --------------------------------------------------
# STEP 7: DOWNLOAD REPORTS
# --------------------------------------------------

if report is not None:

    st.divider()
    st.header("7. Download Assessment Reports")

    markdown_report = generate_markdown_report(report)

    json_report = generate_json_report(report)

    csv_report = generate_findings_csv(report)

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


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Multi-Agent Security Assessment Tool | "
    "AI-generated findings require human verification."
)
