import os
from typing import Optional
from pydantic import BaseModel, Field

class AzureConfig(BaseModel):
    api_key: Optional[str] = Field(default_factory=lambda: os.getenv("AZURE_KEY") or os.getenv("AZURE_API_KEY"))
    api_base: Optional[str] = Field(default_factory=lambda: os.getenv("AZURE_OPENAI_ENDPOINT") or os.getenv("AZURE_API_BASE"))
    api_version: str = "2025-03-01-preview" # Default for newer audio models

class GoogleConfig(BaseModel):
    credentials: Optional[str] = Field(default_factory=lambda: os.getenv("GOOGLE_VERTEX_CREDENTIAL") or os.getenv("GOOGLE_APPLICATION_CREDENTIALS"))
    project: Optional[str] = Field(default_factory=lambda: os.getenv("GOOGLE_VERTEX_PROJECT") or os.getenv("VERTEX_PROJECT"))
    location: Optional[str] = Field(default_factory=lambda: os.getenv("GOOGLE_VERTEX_LOCATION") or os.getenv("VERTEX_LOCATION"))

class AliyunConfig(BaseModel):
    api_key: Optional[str] = Field(default_factory=lambda: os.getenv("ALIYUN_API_KEY") or os.getenv("DASHSCOPE_API_KEY"))
    api_base: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"

class LLMConfig(BaseModel):
    azure: AzureConfig = Field(default_factory=AzureConfig)
    google: GoogleConfig = Field(default_factory=GoogleConfig)
    aliyun: AliyunConfig = Field(default_factory=AliyunConfig)
    
    def apply_env(self):
        """Apply configurations to environment variables for LiteLLM"""
        if self.azure.api_key:
            os.environ["AZURE_API_KEY"] = self.azure.api_key
        if self.azure.api_base:
            os.environ["AZURE_API_BASE"] = self.azure.api_base
        if self.azure.api_version:
             os.environ["AZURE_API_VERSION"] = self.azure.api_version
            
        if self.google.credentials:
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = self.google.credentials
        if self.google.project:
            os.environ["VERTEX_PROJECT"] = self.google.project
        if self.google.location:
            os.environ["VERTEX_LOCATION"] = self.google.location
            
        if self.aliyun.api_key:
            os.environ["ALIYUN_API_KEY"] = self.aliyun.api_key
