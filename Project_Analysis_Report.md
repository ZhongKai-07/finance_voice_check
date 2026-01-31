# 项目深度分析报告 (Project Analysis Report)

**生成日期**: 2026-01-27
**版本**: V2.0 (基于最新代码库分析)

## 1. 项目概述 (Project Overview)

本项目是一个**金融合规质量检测系统 (Financial Compliance Quality Inspection System)**，旨在自动化分析金融销售电话录音，确保销售流程符合监管要求（如风险揭示、身份核实、订单确认等）。

系统基于一个自研的 Python SDK (`llm_connector`) 构建，该 SDK 封装了对多云端大模型（Azure OpenAI, Aliyun Qwen）的统一调用接口。

**核心价值**:
- **自动化质检**: 取代人工听录音，大幅降低合规成本。
- **全流程覆盖**: 从音频转写 (ASR) 到说话人分离 (Diarization)，再到基于 LLM 的合规分析。
- **多模型协同**: 灵活调度不同模型处理擅长的任务（如 GPT-4o 处理语音，GPT-5/Qwen 处理逻辑分析）。

## 2. 整体架构分析 (Architecture Analysis)

项目采用清晰的分层架构，实现了业务逻辑与底层模型调用的解耦。

```mermaid
graph TD
    User[Frontend / User] --> App[Streamlit App / CLI]
    App --> FinanceCompliance[Finance Compliance Module]
    
    subgraph "Finance Compliance Layer"
        FinanceCompliance --> Engine[Compliance Engine]
        Engine --> AudioProcessor[Audio Processor]
        Engine --> Strategy[Strategy Pattern (Bond/Stock)]
        Strategy --> KB[Knowledge Base (RAG)]
    end
    
    subgraph "Infrastructure Layer (SDK)"
        AudioProcessor --> LLMConn[LLM Connector]
        Strategy --> LLMConn
        LLMConn --> Handler[Handlers (Chat/Audio)]
        Handler --> LiteLLM[LiteLLM / Requests]
    end
    
    subgraph "Model Providers"
        LiteLLM --> Azure[Azure OpenAI]
        LiteLLM --> Aliyun[Aliyun Qwen]
    end
```

### 2.1 基础设施层: `llm_connector`
这是一个独立的 SDK，采用 **Facade 模式** (`LLMConnector` 类) 对外提供统一接口。
- **核心组件**:
    - `client.py`: 门面类，负责路由分发。
    - `handlers/chat_handler.py`: 处理文本生成。**亮点**: 通过 `openai/` 前缀映射和参数注入，成功适配了 LiteLLM 原生不支持的 Aliyun Qwen 模型。
    - `handlers/audio_handler.py`: 处理音频转写。**亮点**: 实现了复杂的 Diarization 结果解析和去重逻辑 (`format_diarization_to_text`)，解决了 Azure 返回重复片段的问题。
    - `config.py`: 基于 Pydantic 的强类型配置管理 (`AzureConfig`, `AliyunConfig`)。

### 2.2 业务核心层: `finance_compliance`
- **核心引擎 (`ComplianceEngine`)**: 负责协调音频处理和合规分析。
- **策略模式 (`strategies/`)**: 针对不同金融产品（债券、股票等）定义不同的检查规则。
    - `BondStrategy`: 实现了债券销售的特定合规检查逻辑。
    - **Prompt 工程**: 采用 "Role + Task + Constraint + Output Format" 的结构化提示词。
- **RAG 增强 (`core/knowledge_base.py`)**: 
    - 集成 `ChromaDB` 和 `SentenceTransformers`。
    - 实现了**混合检索**：基础规则（文件模板）+ 补充知识（向量检索）。
    - 解决了 LLM 在特定业务名词（如 "背对背交易"）理解上的幻觉问题。

### 2.3 表现层: `app.py`
- 基于 `Streamlit` 构建的快速原型。
- 实现了文件上传、参数配置、实时进度展示和结构化报告渲染。

## 3. 关键技术特性 (Key Technical Features)

1.  **多模态处理流水线**:
    - 音频 -> 文本 (ASR + Diarization) -> 结构化数据 (LLM Analysis)。
    - 特别针对 Azure `gpt-4o-transcribe-diarize` 模型输出的 JSON 格式进行了深度适配。

2.  **检索增强生成 (RAG)**:
    - 在 `BondStrategy` 中动态注入检索到的上下文。
    - 使用 `all-MiniLM-L6-v2` 模型进行本地 Embedding，保证了数据的隐私性（未上传至第三方 Embedding API）。

3.  **异构模型集成**:
    - **Azure OpenAI**: 用于高精度的 ASR 和复杂的逻辑推理 (GPT-4o/GPT-5)。
    - **Aliyun Qwen**: 作为高性价比的替代方案集成，展示了 SDK 的扩展性。

4.  **稳健性设计**:
    - **Pydantic 数据校验**: 严格定义 `ComplianceReport` 和 `DialogueTurn`，防止 LLM 输出格式错误导致系统崩溃。
    - **JSON 容错解析**: 在 Strategy 中实现了对 Markdown 代码块的自动清洗，增强了对不同模型输出风格的适应性。

## 4. 代码结构 (Code Structure)

```text
llm_connector/
├── llm_connector/              # SDK 核心包
│   ├── client.py               # Facade 入口
│   ├── config.py               # 配置定义
│   └── handlers/               # 具体实现处理器
│       ├── audio_handler.py    # ASR 与 Diarization 逻辑
│       └── chat_handler.py     # LLM 聊天逻辑 (含 Aliyun 适配)
├── finance_compliance/         # 业务应用模块
│   ├── core/
│   │   ├── compliance_engine.py # 业务编排
│   │   ├── audio_processor.py   # 音频预处理
│   │   └── knowledge_base.py    # RAG 向量库实现
│   ├── strategies/             # 策略模式实现
│   │   ├── base_strategy.py     # 策略基类
│   │   └── bond_strategy.py     # 债券合规策略
│   ├── models/                 # 业务数据模型
│   ├── prompts/                # Prompt 模板文件
│   ├── main.py                 # CLI 入口 (含性能埋点)
│   └── app.py                  # Streamlit Web 入口
├── demo.py                     # SDK 功能演示
└── requirements.txt            # 项目依赖
```

## 5. 待改进与优化建议 (Future Improvements)

1.  **向量库持久化**: 当前 ChromaDB 使用内存模式 (`chromadb.Client()`)，重启后知识库需重新构建。建议改为持久化存储。
2.  **异步并发优化**: 虽然 SDK 支持 async，但 `main.py` 中的处理流程目前是串行的。可以优化为音频上传与 RAG 检索并行执行。
3.  **Prompt 管理**: 目前 Prompt 散落在代码和 txt 文件中，建议引入专门的 Prompt 管理工具或更统一的配置方式。
4.  **测试覆盖率**: 增加了 `demo.py` 和手动测试，但缺乏系统的单元测试 (`pytest`)，特别是针对核心解析逻辑的测试。

## 6. 总结 (Conclusion)

本项目已完成从单一 SDK 到完整业务系统的演进。代码结构清晰，设计模式应用得当（Facade, Strategy），并成功融合了前沿的 RAG 技术。系统具备良好的扩展性，能够轻松适配新的模型提供商和新的金融业务场景。
