from typing import List, Dict, Optional, Union, AsyncGenerator, Any
from .config import LLMConfig
from .handlers.chat_handler import ChatHandler
from .handlers.audio_handler import AudioHandler
from dotenv import load_dotenv, find_dotenv

# Load env vars at module level or allow user to call explicit load
load_dotenv(find_dotenv())

class LLMConnector:
    def __init__(self, model_str: str = "azure;gpt-4o"):
        """
        Initialize the LLM Connector.
        
        Args:
            model_str: Format "provider;model_name" (e.g., "azure;gpt-5")
        """
        self._parse_model_str(model_str)
        
        # Initialize Config and Apply Environment Variables
        self.config = LLMConfig()
        self.config.apply_env()
        
        # Initialize Handlers
        self.chat_handler = ChatHandler()
        self.audio_handler = AudioHandler()

    def _parse_model_str(self, model_str: str):
        parts = model_str.split(";")
        if len(parts) < 2:
            raise ValueError("model_str must be in format 'provider;model_name'")
        self.service_provider = parts[0].strip()
        self.model_name = parts[1].strip()

    async def chat(
        self, 
        messages: List[Dict[str, str]], 
        stream: bool = False,
        **kwargs
    ) -> Union[str, AsyncGenerator[str, None]]:
        """
        Send a chat completion request (Async).
        """
        return await self.chat_handler.chat_async(
            service_provider=self.service_provider,
            model_name=self.model_name,
            messages=messages,
            stream=stream,
            **kwargs
        )

    async def transcribe(
        self,
        audio_file_path: str,
        prompt: Optional[str] = None,
        known_speaker_names: Optional[List[str]] = None,
        known_speaker_references: Optional[List[str]] = None,
        is_diarize: Optional[bool] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Transcribe audio file (Async).
        
        Args:
            is_diarize: Set to True to force diarization logic (chunking='auto', response_format='diarized_json'),
                        regardless of whether the model name contains 'diarize'.
        """
        return await self.audio_handler.transcribe_async(
            service_provider=self.service_provider,
            model_name=self.model_name,
            audio_file_path=audio_file_path,
            prompt=prompt,
            known_speaker_names=known_speaker_names,
            known_speaker_references=known_speaker_references,
            is_diarize=is_diarize,
            **kwargs
        )

    def update_model(self, model_str: str):
        """Update the current model configuration."""
        self._parse_model_str(model_str)

    @staticmethod
    def format_diarization(response: Any) -> str:
        """Helper to format diarization response to readable text."""
        from llm_connector.handlers.audio_handler import AudioHandler
        return AudioHandler.format_diarization_to_text(response)
