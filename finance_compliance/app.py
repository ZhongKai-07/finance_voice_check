import streamlit as st
import asyncio
import os
import sys
import tempfile
from typing import List

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm_connector.client import LLMConnector
from finance_compliance.core.audio_processor import AudioProcessor
from finance_compliance.core.compliance_engine import ComplianceEngine
from finance_compliance.models.data_models import DialogueTurn, ComplianceReport

# Page Config
st.set_page_config(
    page_title="Finance Compliance AI",
    page_icon="🛡️",
    layout="wide"
)

# --- CSS Styling ---
st.markdown("""
<style>
    .report-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 10px;
    }
    .status-pass { color: green; font-weight: bold; }
    .status-fail { color: red; font-weight: bold; }
    .status-warn { color: orange; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# --- Session State Management ---
if 'dialogue' not in st.session_state:
    st.session_state.dialogue = None
if 'report' not in st.session_state:
    st.session_state.report = None
if 'is_processing' not in st.session_state:
    st.session_state.is_processing = False

# --- Async Helper ---
def run_async(coro):
    return asyncio.run(coro)

async def process_pipeline(audio_path: str, product_type: str):
    # Initialize Connectors
    # Note: In a real app, these should be cached resources
    audio_connector = LLMConnector("azure;gpt-4o-transcribe")
    compliance_connector = LLMConnector("azure;gpt-5")
    
    audio_processor = AudioProcessor(audio_connector)
    engine = ComplianceEngine(compliance_connector)
    
    # Step 1: Transcribe
    with st.spinner("🎧 Transcribing audio... (This may take a minute)"):
        dialogue = await audio_processor.process_audio(audio_path, is_diarize=False)
        st.session_state.dialogue = dialogue
    
    # Step 2: Analyze
    with st.spinner(f"🔍 Analyzing compliance for {product_type}..."):
        report = await engine.analyze_compliance(dialogue, product_type)
        st.session_state.report = report

# --- Main UI ---
def main():
    st.title("🛡️ Financial Compliance AI Audit System")
    st.markdown("Upload a sales call recording to automatically check for compliance violations.")

    # Sidebar: Configuration
    with st.sidebar:
        st.header("Configuration")
        product_type = st.radio(
            "Select Product Type",
            ("Bond", "Equities", "Funds", "Structured product")
        )
        
        st.info(f"Current Mode: **{product_type} Compliance Check**")
        st.markdown("---")
        st.markdown("Powered by Azure OpenAI (GPT-4o & GPT-5)")

    # Main Area: Upload
    uploaded_file = st.file_uploader("Upload Audio File", type=['wav', 'mp3', 'm4a'])

    if uploaded_file:
        # Display file info
        st.success(f"File uploaded: {uploaded_file.name} ({uploaded_file.size / 1024:.1f} KB)")
        
        # Action Button
        if st.button("🚀 Start Compliance Check", type="primary", disabled=st.session_state.is_processing):
            st.session_state.is_processing = True
            
            # Save temp file
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name
            
            try:
                # Run Pipeline
                run_async(process_pipeline(tmp_path, product_type))
            except Exception as e:
                st.error(f"An error occurred: {str(e)}")
            finally:
                # Cleanup and reset state
                os.remove(tmp_path)
                st.session_state.is_processing = False

    # --- Results Display ---
    if st.session_state.dialogue:
        st.markdown("---")
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("📝 Transcribed Dialogue")
            # Format dialogue for display
            dialogue_text = "\n\n".join([f"**{t.speaker}**: {t.content}" for t in st.session_state.dialogue])
            st.text_area("Full Transcript", value=dialogue_text, height=600)

        with col2:
            st.subheader("📊 Compliance Report")
            
            if st.session_state.report:
                report = st.session_state.report
                
                # Summary Card
                st.markdown(f"""
                <div class="report-card">
                    <h4>Summary</h4>
                    <p>{report.dialogue_summary}</p>
                    <p><strong>Final Order Confirmed:</strong> 
                        <span class="{'status-pass' if report.final_order_confirmed else 'status-fail'}">
                            {'YES' if report.final_order_confirmed else 'NO'}
                        </span>
                    </p>
                </div>
                """, unsafe_allow_html=True)
                
                # Checklist
                st.markdown("#### Compliance Checklist")
                for item in report.checklist:
                    icon = "✅" if item.status == "Confirmed" else ("⚠️" if item.status == "Incomplete" else "❌")
                    with st.expander(f"{icon} {item.category} - {item.requirement}"):
                        st.markdown(f"**Status:** {item.status}")
                        st.markdown(f"**Analysis:** {item.analysis}")
                        if item.evidence:
                            st.info(f"🗣️ Quote: \"{item.evidence}\"")

                # Download Button
                st.download_button(
                    label="📥 Download Report (JSON)",
                    data=report.model_dump_json(indent=2),
                    file_name="compliance_report.json",
                    mime="application/json"
                )

if __name__ == "__main__":
    main()
