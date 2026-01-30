# AWS Resource Classification Engine (LangGraph + Gemini)

This project implements a sophisticated **AI-driven classification pipeline** for AWS resources. It leverages **LangGraph** to orchestrate a multi-stage workflow that analyzes infrastructure data and automatically assigns metadata (Client, Environment, Infrastructure Version) based on organizational standards.

## 🏗 Architecture Overview

The core of the system is a **LangGraph State Machine** designed for high-reasoning accuracy and high-throughput processing.

```mermaid
graph TD
    subgraph LangGraph_State_Machine [LangGraph State Machine]
        Start((Start)) --> StrategicNode[Strategic Node:<br/>Context Analysis and Planning]
        StrategicNode -->|Analyze CSVs| ExecutionNode[Execution Node:<br/>Batch Processing and Action]
        ExecutionNode --> TaskQueueEmpty{Task Queue<br/>Empty?}
        TaskQueueEmpty -->|No: Loop Back| StrategicNode
        TaskQueueEmpty -->|Yes| End((End))
    end

    subgraph LangChain_Interface [LangChain Interface]
        PromptTemplates[Prompt Templates &<br/>System Instructions]
        OutputParser[Output Parser:<br/>Pydantic Structured JSON]
    end

    subgraph Gemini_Model_Layer [Gemini Model Layer]
        GeminiPro[Gemini 1.5 Pro:<br/>High Reasoning & Context]
        GeminiFlash[Gemini 1.5 Flash:<br/>High Throughput & Low Latency]
    end

    subgraph Global_State [Global State]
        Memory[Shared Context & Memory]
    end

    %% Relationships
    StrategicNode <--> Memory
    ExecutionNode <--> Memory
    StrategicNode --> PromptTemplates
    ExecutionNode --> PromptTemplates
    PromptTemplates --> GeminiPro
    PromptTemplates --> GeminiFlash
    GeminiPro --> OutputParser
    GeminiFlash --> OutputParser
    OutputParser --> ExecutionNode
```

### 🧠 AI Interaction Model
- **Strategic Node (Gemini 1.5 Pro)**: Acts as the "Cloud Architect." It analyzes the primary 'Source of Truth' CSV files to synthesize a global classification strategy. It handles deep context and complex pattern recognition.
- **Execution Node (Gemini 1.5 Flash)**: Acts as the "Infrastructure Engineer." It takes the strategy from the Strategic Node and applies it to large batches of resources (~1000 per batch) at high speed.
- **Structured Output**: Uses Pydantic models to ensure the AI's response adheres to a strict schema, including Client, Environment, Infrastructure version (V1-V4), and Specific Environment identifiers.

## 🚀 Key Features

*   **Resumable Execution**: The pipeline saves state to disk (`classification_state.pkl`). If interrupted, it can resume from the last successful chunk.
*   **Context-Aware**: Rather than classifying resources in isolation, it builds a global context (Naming conventions, Tag patterns, Inheritance rules) before processing.
*   **Multi-Model Strategy**: Optimizes cost and performance by using the Pro model for planning and the Flash model for bulk execution.
*   **Infrastructure V1-V4 Detection**: Automatically identifies if resources were created via Click-ops, Terraform, Pulumi, or Legacy methods.

## 📂 Project Structure

*   `agents.py`: Defines the specialized AI agents and their system prompts.
*   `graph.py`: Defines the LangGraph workflow, nodes, and conditional edges.
*   `main.py`: The entry point that handles data loading, state management, and CSV generation.
*   `langgraph-aws-analyzer/`: Directory for state persistence and final output.

## 🛠 Setup & Usage

1.  **Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Environment Variables**: Create a `.env` file:
    ```env
    GOOGLE_API_KEY=your_gemini_api_key
    ```

3.  **Data Input**:
    Place the following files in the project root:
    - `AWS Config Staging.csv`
    - `AWS Resource Explorer Staging.csv`
    - `pulumi-cloud-import/pulumi-cloud-import-aws/import.json`

4.  **Run**:
    ```bash
    python3 main.py
    ```

## 📊 Resulting Output

The system generates a `resource-tagged.csv` containing:
- **Client**: Example 1, Example 2, or Shared.
- **Environment**: Production, Staging, Demo, etc.
- **Infrastructure**: V1-V4 classification.
- **ClassificationSource**: A detailed explanation of why the AI made that specific choice (e.g., "Pass 2 - Naming: example1-prod prefix").
