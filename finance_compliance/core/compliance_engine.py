from typing import Dict, Type
from llm_connector.client import LLMConnector
from finance_compliance.strategies.base_strategy import BaseStrategy
from finance_compliance.strategies.bond_strategy import BondStrategy
from finance_compliance.models.data_models import ComplianceReport

class ComplianceEngine:
    def __init__(self, llm_connector: LLMConnector):
        self.llm_connector = llm_connector
        self.strategies: Dict[str, BaseStrategy] = {}
        self._register_default_strategies()

    def _register_default_strategies(self):
        self.register_strategy("bond", BondStrategy())
        # Future: register stock, option strategies

    def register_strategy(self, name: str, strategy: BaseStrategy):
        self.strategies[name.lower()] = strategy

    async def analyze_compliance(self, dialogue, product_type: str) -> ComplianceReport:
        strategy = self.strategies.get(product_type.lower())
        if not strategy:
            raise ValueError(f"No strategy found for product type: {product_type}")
            
        print(f"[ComplianceEngine] Analyzing using strategy: {strategy.get_product_type()}")
        return await strategy.analyze(dialogue, self.llm_connector)
