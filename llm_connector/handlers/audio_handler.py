import os
import logging
from typing import Optional, List, Dict, Any
from litellm import atranscription
from llm_connector.utils.file_utils import to_data_url

logger = logging.getLogger(__name__)

class AudioHandler:
    def __init__(self):
        pass

    async def transcribe_async(
        self,
        service_provider: str,
        model_name: str,
        audio_file_path: str,
        prompt: Optional[str] = None,
        known_speaker_names: Optional[List[str]] = None,
        known_speaker_references: Optional[List[str]] = None,
        is_diarize: Optional[bool] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Execute an async audio transcription.
        
        Args:
            service_provider: Must be 'azure' for now.
            model_name: The deployment name in Azure.
            audio_file_path: Path to the audio file.
            prompt: Optional prompt (Only for non-diarize models).
            known_speaker_names: List of speaker names (Only for diarize models).
            known_speaker_references: List of file paths to reference audio (Only for diarize models).
            is_diarize: Force enable/disable diarization logic. If None, infers from model name.
            **kwargs: Additional args.
        """
        if service_provider.lower() != 'azure':
            raise NotImplementedError("Audio transcription is currently only optimized for Azure.")

        # Determine diarization mode: Explicit flag > Model name inference
        if is_diarize is None:
            is_diarize = "diarize" in model_name.lower()
        
        # Prepare file
        if not os.path.exists(audio_file_path):
            raise FileNotFoundError(f"Audio file not found: {audio_file_path}")
            
        audio_file = open(audio_file_path, "rb")
        
        # Base parameters
        params = {
            "model": f"azure/{model_name}",
            "file": audio_file,
            "api_base": os.getenv("AZURE_OPENAI_ENDPOINT"),
            "api_key": os.getenv("AZURE_KEY") or os.getenv("AZURE_API_KEY"),
            "api_version": "2025-03-01-preview" # Explicitly set version for preview features
        }
        
        # Model-specific logic
        if is_diarize:
            if prompt:
                logger.warning("Prompt is not supported for diarization models. Ignoring prompt.")
            
            # Mandatory for diarize if audio > 30s, but good practice generally
            params["chunking_strategy"] = "auto" 
            
            # Logic for Diarize Models (supports: json, text, diarized_json)
            user_format = kwargs.get("response_format")
            if user_format:
                if user_format not in ["json", "text", "diarized_json"]:
                     raise ValueError(f"Invalid response_format '{user_format}' for diarize model. Must be one of: json, text, diarized_json")
                params["response_format"] = user_format
            else:
                # Default to diarized_json if is_diarize=True, else json
                params["response_format"] = "diarized_json"
            
            extra_body = {}
            if known_speaker_names:
                extra_body["known_speaker_names"] = known_speaker_names
            
            if known_speaker_references:
                # Convert file paths to Data URLs
                data_urls = [to_data_url(ref) for ref in known_speaker_references]
                extra_body["known_speaker_references"] = data_urls
                
            if extra_body:
                params["extra_body"] = extra_body

            # Filter out unsupported parameters for diarization models
            # According to docs: "gpt-4o-transcribe-diarize ... does not support prompts, logprobs, or timestamp_granularities[]"
            unsupported_keys = ["prompt", "logprobs", "timestamp_granularity", "timestamp_granularities"]
            for key in unsupported_keys:
                if key in kwargs:
                    logger.warning(f"Parameter '{key}' is not supported for diarization models. Ignoring.")
                    kwargs.pop(key, None)
                
        else:
            # Logic for Standard Transcribe Models (supports: json, text)
            if prompt:
                params["prompt"] = prompt
            
            user_format = kwargs.get("response_format")
            if user_format:
                if user_format not in ["json", "text"]:
                    raise ValueError(f"Invalid response_format '{user_format}' for standard transcribe model. Must be one of: json, text")
                params["response_format"] = user_format
            else:
                params["response_format"] = "json"

        # Merge other kwargs
        params.update(kwargs)

        try:
            logger.info(f"Starting transcription with model: {model_name}, diarize={is_diarize}")
            # litellm.atranscription delegates to openai.audio.transcriptions.create
            response = await atranscription(**params)
            return response
            
        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            raise
        finally:
            audio_file.close()

    @staticmethod
    def format_diarization_to_text(response: Any) -> str:
        """
        Convert a diarized_json response object to a readable string format.
        Format:
        Speaker A: Hello world
        Speaker B: Hi there
        """
        # Check if response has segments (diarized_json format)
        if not hasattr(response, 'segments') or not response.segments:
            # Fallback for standard text/json response
            if hasattr(response, 'text'):
                return response.text
            return str(response)

        formatted_lines = []
        seen_segment_ids = set()
        
        for segment in response.segments:
            # Handle object-like segment (Pydantic model) or dict
            if isinstance(segment, dict):
                seg_id = segment.get('id')
                speaker = segment.get('speaker', 'Unknown')
                text = segment.get('text', '').strip()
            else:
                seg_id = getattr(segment, 'id', None)
                speaker = getattr(segment, 'speaker', 'Unknown')
                text = getattr(segment, 'text', '').strip()
            
            # Deduplicate by segment ID if available
            if seg_id is not None:
                if seg_id in seen_segment_ids:
                    continue
                seen_segment_ids.add(seg_id)
            
            formatted_lines.append(f"Speaker {speaker}: {text}")
        
        return "\n".join(formatted_lines)
