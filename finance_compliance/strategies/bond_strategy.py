import json
from typing import List
from finance_compliance.strategies.base_strategy import BaseStrategy
from finance_compliance.models.data_models import DialogueTurn, ComplianceReport, ComplianceCheckItem
from finance_compliance.core.knowledge_base import KnowledgeBase

class BondStrategy(BaseStrategy):
    def __init__(self):
        self.kb = KnowledgeBase()

    def get_product_type(self) -> str:
        return "bond"

    def get_system_prompt(self, rag_context: str = "") -> str:
        # Fetch the rules dynamically from Knowledge Base
        rules_content = self.kb.get_compliance_rules("bond")
        
        return f"""
你是一名专业的金融合规质检专家。你的任务是根据提供的【合规话术模板】对【销售录音文本】进行定性分析，以减轻人工质检的负担。
但是需要注意，【销售录音文本】是通过ASR识别得到的，可能存在识别错误或缺失的情况。你需要对这种情况具有一定的处理能力。

### 核心任务
1. **要素完备性检查**：逐条核对录音中是否涵盖了模板要求的关键合规要素。
2. **下单确认判断**：判断销售人员是否获得了客户明确的最终下单确认。

### 合规话术模板
{rules_content}

{rag_context}

### 分析要求
1. **不要打分**。请使用定性评价。
2. 对于每个检查项，判断状态为：
   - **Confirmed (确实)**: 销售明确提及且信息完整/客户已确认。
   - **Incomplete (不完善)**: 提及了但信息模糊、不全或流程有瑕疵。
   - **Missing (缺失)**: 完全未提及。
3. 必须提取原文证据（Quote）来支持你的判断。

### 输出格式
请直接输出合法的 JSON 对象，不要包含 Markdown 格式标记（如 ```json）。结构如下：
{{
  "summary": "对话简要总结",
  "checklist": [
    {{
      "category": "1. 核实客户身份",
      "requirement": "确认客户称呼",
      "status": "Confirmed",
      "evidence": "销售：请问是王云先生吗？ 客户：是的。",
      "analysis": "销售准确核实了客户姓名。"
    }},
    ...
  ],
  "final_order_confirmed": true,
  "final_order_evidence": "客户：确认，可以。"
}}
"""

    async def analyze(self, dialogue: List[DialogueTurn], llm_client) -> ComplianceReport:
        dialogue_text = self.format_dialogue(dialogue)
        
        # RAG Step: Retrieve supplementary info based on dialogue content
        # Use the first 500 chars of dialogue as query for efficiency
        query = dialogue_text[:1000]
        rag_context = self.kb.retrieve_supplementary_info(query)
        if rag_context:
            print(f"[{self.__class__.__name__}] RAG retrieved context for prompt injection.")
            
        system_prompt = self.get_system_prompt(rag_context)
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"对话内容如下：\n{dialogue_text}"}
        ]
        
        print(f"[{self.__class__.__name__}] Sending request to LLM (Model: {llm_client.model_name})...")
        
        # Call LLM
        response_str = await llm_client.chat(messages, response_format={"type": "json_object"})
        
        # Parse Result
        try:
            # Clean potential markdown code blocks if LLM ignores instruction
            if response_str.startswith("```json"):
                response_str = response_str[7:]
            if response_str.endswith("```"):
                response_str = response_str[:-3]
                
            result = json.loads(response_str)
            
            checklist = [ComplianceCheckItem(**item) for item in result.get("checklist", [])]
            
            report = ComplianceReport(
                report_id="REP_BOND_001",
                product_type=self.get_product_type(),
                dialogue_summary=result.get("summary", ""),
                checklist=checklist,
                final_order_confirmed=result.get("final_order_confirmed", False),
                final_order_evidence=result.get("final_order_evidence", ""),
                raw_dialogue=dialogue
            )
            return report
            
        except Exception as e:
            print(f"Error parsing LLM response: {e}")
            print(f"Raw Response: {response_str}")
            # Return empty error report
            return ComplianceReport(
                report_id="ERR", 
                product_type=self.get_product_type(),
                dialogue_summary=f"Analysis failed: {str(e)}",
                checklist=[],
                final_order_confirmed=False,
                raw_dialogue=dialogue
            )
