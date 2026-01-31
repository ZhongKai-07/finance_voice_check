from abc import ABC, abstractmethod
from typing import List
from finance_compliance.models.data_models import DialogueTurn, ComplianceReport

class BaseStrategy(ABC):
    @abstractmethod
    def get_product_type(self) -> str:
        pass

    @abstractmethod
    def get_system_prompt(self) -> str:
        pass

    @abstractmethod
    async def analyze(self, dialogue: List[DialogueTurn], llm_client) -> ComplianceReport:
        pass
    
    def format_dialogue(self, dialogue: List[DialogueTurn]) -> str:
        return "\n".join([f"{t.speaker}: {t.content}" for t in dialogue])
