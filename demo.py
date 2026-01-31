import asyncio
import os
from llm_connector.client import LLMConnector

# Mocking env vars for demonstration purposes if they don't exist
if not os.getenv("AZURE_KEY"):
    print("Warning: AZURE_KEY not set. Using dummy values for structure verification.")
    os.environ["AZURE_KEY"] = "dummy_key"
    os.environ["AZURE_OPENAI_ENDPOINT"] = "https://dummy.openai.azure.com/"

async def main():
    # 1. Initialize Connector for Chat
    # IMPORTANT: Replace 'gpt-4o' with your ACTUAL Azure Deployment Name
    # connector = LLMConnector("azure;gpt-5")
    
    # print(f"--- Testing Chat (Model: {connector.model_name}) ---")
    # messages = [{"role": "user", "content": "Hello, explain the strategy pattern briefly."}]
    
    # try:
    #     response = await connector.chat(messages)
    #     print("Response:", response)
    # except Exception as e:
    #     print(f"Chat execution skipped: {e}")

    # 2. Initialize Connector for Audio (Diarization)
    print("\n--- Testing Audio Diarization ---")
    
    # CASE A: If your deployment DOES NOT support diarization (e.g., standard gpt-4o-transcribe)
    # We should NOT enable is_diarize, or we must handle the error.
    # Here we simulate a standard transcription call.
    # print("\n--- Testing Standard Transcription (No Diarize) ---")
    # audio_connector_std = LLMConnector("azure;gpt-4o-transcribe") 
    # try:
    #     result = await audio_connector_std.transcribe(
    #         audio_file_path="182578.wav",
    #         is_diarize=False, # Explicitly disable
    #         prompt="hotword: 华泰金控"
    #     )
    #     print("Standard Result:", result)
    # except Exception as e:
    #     print(f"Standard Audio execution skipped: {e}")

    # print("\n--- Testing Standard Transcription (Whisper) ---")
    # audio_connector_std = LLMConnector("azure;whisper") 
    # try:
    #     result = await audio_connector_std.transcribe(
    #         audio_file_path="182578.wav",
    #         is_diarize=False # Explicitly disable
    #     )
    #     print("Standard Result:", result)
    # except Exception as e:
    #     print(f"Standard Audio execution skipped: {e}")


    # CASE B: If your deployment SUPPORTS diarization (e.g., gpt-4o-audio-preview)
    # We pass explicit is_diarize=True
    print("\n--- Testing Audio Diarization (Requires Compatible Model) ---")
    audio_connector_diarize = LLMConnector("azure;whisper") # Use correct model
    
    # For demo safety, we skip this if we know it might fail on standard models, 
    # but here is the code:
    try:
        # NOTE: is_diarize=True forces response_format='diarized_json' by default
        # If your model doesn't support it, this will throw the BadRequestError you saw.
        result = await audio_connector_diarize.transcribe(
            audio_file_path="182578.wav",
            # known_speaker_names=["Alice"],
            # known_speaker_references=["ref_speaker.wav"],
            response_format="json",
            is_diarize=False,
            # language="zh",
            # # timestamp_granularity="text", # This will be auto-filtered by SDK
            # temperature=0.7,
            # extra_body=2
        )
        
        print("\n=== Raw Diarization Result (whisper) ===")
        print(str(result)[:500] + "...") # Print first 500 chars to avoid clutter

        print("\n=== Formatted Conversation (whisper) ===")
        # Use the separate helper method to format the output
        formatted_text = LLMConnector.format_diarization(result)
        print(formatted_text)
        
    except Exception as e:
        print(f"Diarization execution skipped (Expected if model incompatible): {e}")
    finally:
        # cleanup
        if os.path.exists("test_audio.wav"): os.remove("test_audio.wav")
        if os.path.exists("ref_speaker.wav"): os.remove("ref_speaker.wav")

if __name__ == "__main__":
    asyncio.run(main())
