import os
from typing import List, AsyncGenerator, Union, Dict, Any
from litellm import acompletion
import logging

logger = logging.getLogger(__name__)

class ChatHandler:
    def __init__(self):
        pass

    def _format_model_name(self, service_provider: str, model_name: str) -> str:
        provider = service_provider.lower()
        if provider == 'azure':
            return f'azure/{model_name}'
        elif provider == 'google':
            return f'vertex_ai/{model_name}'
        elif provider == 'ollama':
            return f'ollama/{model_name}'
        elif provider == 'aliyun':
            # Explicitly tell litellm to use the OpenAI protocol for Aliyun
            return f'openai/{model_name}'
        return model_name

    async def chat_async(
        self, 
        service_provider: str, 
        model_name: str, 
        messages: List[Dict[str, str]], 
        stream: bool = False,
        **kwargs
    ) -> Union[str, AsyncGenerator[str, None]]:
        """
        Execute an async chat completion.
        
        Args:
            service_provider: 'azure', 'google', 'aliyun', etc.
            model_name: The specific model deployment name.
            messages: List of message dicts.
            stream: Whether to stream the response.
            **kwargs: Additional arguments for litellm (temperature, etc.)
        """
        model = self._format_model_name(service_provider, model_name)
        
        # Handle Aliyun specific config injection
        if service_provider.lower() == 'aliyun':
            kwargs['api_key'] = os.getenv("ALIYUN_API_KEY")
            kwargs['api_base'] = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        
        logger.info(f"Starting chat completion with model: {model}, stream={stream}")
        
        try:
            response = await acompletion(
                model=model,
                messages=messages,
                stream=stream,
                **kwargs
            )
            
            if stream:
                return self._handle_stream(response)
            else:
                return response.choices[0].message.content
                
        except Exception as e:
            logger.error(f"Chat completion failed: {e}")
            raise

    async def _handle_stream(self, response_generator) -> AsyncGenerator[str, None]:
        """Generator to yield stream content."""
        async for chunk in response_generator:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta
