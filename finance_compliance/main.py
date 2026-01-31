import asyncio
import os
import sys
import time

# Add project root to sys.path to allow importing llm_connector
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm_connector.client import LLMConnector
from finance_compliance.core.audio_processor import AudioProcessor
from finance_compliance.core.compliance_engine import ComplianceEngine
from finance_compliance.core.report_generator import ReportGenerator

async def main():
    # 1. Initialize Core Components
    # According to specifications:
    # - Audio Processing: azure;gpt-4o-transcribe
    # - Compliance Analysis: azure;gpt-5
    
    print("[System] Initializing connectors...")
    audio_connector = LLMConnector("azure;gpt-4o-transcribe-diarize")
    compliance_connector = LLMConnector("aliyun;qwen-plus")
    
    audio_processor = AudioProcessor(audio_connector)
    engine = ComplianceEngine(compliance_connector)
    
    # 2. Input Audio File
    # Using the test file from previous steps
    audio_file = "../182578.wav" 
    
    # Create a dummy audio if not exists (for demo purpose)
    if not os.path.exists(audio_file):
        print(f"Audio file not found. Please provide a valid {audio_file}.")
        return

    # 3. Process Audio (ASR + Diarization)
    try:
        t0 = time.time()
        dialogue = await audio_processor.process_audio(audio_file, is_diarize=True)
        t1 = time.time()
        asr_latency = t1 - t0
        print(f"Transcribed {len(dialogue)} turns of dialogue.")
        print(f"[Metrics] ASR Latency: {asr_latency:.2f}s")
        print("\n=== Formatted Conversation (Speaker-separated) ===")
        # Use the separate helper method to format the output
        formatted_text = LLMConnector.format_diarization(dialogue)
        print(formatted_text)

    except Exception as e:
        print(f"Audio processing failed: {e}")
        return

    # 4. Analyze Compliance
    # Product type: 'bond'
    report = None
    try:
        t2 = time.time()
        report = await engine.analyze_compliance(dialogue, product_type="bond")
        t3 = time.time()
        analysis_latency = t3 - t2
        print(f"[Metrics] Compliance Analysis Latency: {analysis_latency:.2f}s")
        print(f"[Metrics] Total End-to-End Latency: {t3 - t0:.2f}s")

    except Exception as e:
        print(f"Compliance analysis failed: {e}")
        return

    # 5. Generate Report
    if report:
        ReportGenerator.print_summary(report)
        ReportGenerator.export_json(report, "compliance_report.json")

if __name__ == "__main__":
    asyncio.run(main())
