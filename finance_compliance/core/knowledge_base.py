import os
import chromadb
from chromadb.utils import embedding_functions

class KnowledgeBase:
    """
    Knowledge retrieval system supporting both file-based templates and 
    Vector DB (RAG) for supplementary context.
    """
    
    def __init__(self, base_path: str = None):
        if base_path is None:
            self.base_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "prompts")
        else:
            self.base_path = base_path
            
        # Initialize ChromaDB (Persistent or In-Memory)
        # Using In-Memory for demo purposes to avoid file locks issues
        self.chroma_client = chromadb.Client()
        
        # Use default sentence-transformers embedding
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        
        self.collection = self.chroma_client.get_or_create_collection(
            name="compliance_rules",
            embedding_function=self.embedding_fn
        )
        
        # Populate Vector DB with some demo knowledge
        self._populate_vector_db()

    def _populate_vector_db(self):
        """Inject some supplementary knowledge into Vector DB for RAG demo."""
        if self.collection.count() > 0:
            return

        documents = [
            "专业投资者(PI)定义：拥有投资组合不少于800万港币或等值外币的个人；或拥有投资组合不少于800万港币或总资产不少于4000万港币的公司。",
            "背对背交易(Back-to-Back)解释：指华泰金控作为主事人，直接与客户进行交易，同时在市场上进行反向对冲交易。利润来源为买卖价差。",
            "非复杂产品风险：通常指结构简单、易于理解、流动性较好的产品，如国债、蓝筹股等。不需要进行复杂的衍生品风险披露。",
            "集中度风险披露要求：当客户持仓超过其净资产的30%(高风险客户)或60%(低风险客户)时，必须明确告知集中度风险并获得确认。",
            "派息频率(Coupon Frequency)：通常为每半年(Semi-annual)或每年(Annual)。如果销售说'每个月派息'，通常是错误的，需要仔细核对产品说明书。"
        ]
        
        ids = [f"rule_{i}" for i in range(len(documents))]
        
        self.collection.add(
            documents=documents,
            ids=ids
        )
        print(f"[KnowledgeBase] Populated Vector DB with {len(documents)} knowledge items.")

    def get_compliance_rules(self, product_type: str) -> str:
        """Retrieve the static checklist template."""
        filename = f"{product_type}_compliance_template.txt"
        file_path = os.path.join(self.base_path, filename)
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except FileNotFoundError:
            return f"No specific compliance template found for {product_type}."

    def retrieve_supplementary_info(self, query: str, n_results: int = 2) -> str:
        """
        RAG: Retrieve relevant supplementary knowledge based on the dialogue context.
        """
        results = self.collection.query(
            query_texts=[query],
            n_results=n_results
        )
        
        if not results['documents'][0]:
            return ""
            
        knowledge_text = "\n".join([f"- {doc}" for doc in results['documents'][0]])
        return f"\n### 补充业务知识 (RAG Retrieved)\n{knowledge_text}\n"
