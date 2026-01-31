import json
from typing import List
from llm_connector.client import LLMConnector
from finance_compliance.models.data_models import DialogueTurn

class AudioProcessor:
    def __init__(self, connector: LLMConnector):
        self.connector = connector

    async def process_audio(self, file_path: str, is_diarize: bool = True) -> List[DialogueTurn]:
        """
        Transcribe audio and convert to structured DialogueTurn list.
        """
        print(f"[AudioProcessor] Transcribing {file_path}...")
        
        # Call LLM Connector
        raw_result = await self.connector.transcribe(
            audio_file_path=file_path,
            is_diarize=is_diarize,
            response_format="diarized_json" if is_diarize else "json",
            language="zh"
        )
        
        dialogue_turns = []
        
        # Parse result based on format
        if hasattr(raw_result, 'segments'):
            for seg in raw_result.segments:
                # Handle object or dict
                if isinstance(seg, dict):
                    speaker = seg.get('speaker', 'Unknown')
                    text = seg.get('text', '').strip()
                else:
                    speaker = getattr(seg, 'speaker', 'Unknown')
                    text = getattr(seg, 'text', '').strip()
                
                dialogue_turns.append(DialogueTurn(speaker=speaker, content=text))
        else:
            # Fallback for non-diarized
            text = getattr(raw_result, 'text', str(raw_result))
            dialogue_turns.append(DialogueTurn(speaker="Unknown", content=text))
            
        return dialogue_turns
