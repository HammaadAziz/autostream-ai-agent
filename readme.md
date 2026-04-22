# AutoStream AI Sales Agent (Maya)
## Live Demo
Try the Deployed app here:
https://autostream-ai-agent-dtpi5lrskxwt86wgrwkugq.streamlit.app

---

Maya is a conversational AI sales assistant built for a fictional SaaS product, **AutoStream** — a platform for automated video editing.

The agent:
- Answers product and pricing questions using a local knowledge base (RAG)
- Detects high-intent users
- Collects lead details (name, email, platform)
- Triggers a backend action only after all required data is captured

This project focuses on building a **stateful, controlled agent workflow**, rather than a free-form chatbot.


### Feature Matrix

| Feature Type | Feature Description | Status |
| :--- | :--- | :---: |
| **Required** | RAG-based Product & Pricing Support | ✅ |
| **Required** | High-Intent User Detection | ✅ |
| **Required** | Lead Details Collection (Name, Email, Platform) | ✅ |
| **Required** | Tool Execution (Mock Backend Lead Capture) | ✅ |
| **Required** | Stateful Agent Workflow (LangGraph) | ✅ |
| ⭐️ **Supplemental** | **RAG Query Rewriting:** Maps conversational synonyms to document headers. | ✅ |
| ⭐️ **Supplemental** | **Unified Extraction:** Classifies intent and extracts data in a single LLM call. | ✅ |
| ⭐️ **Supplemental** | **Multi-Intent Handling:** Handles questions asked *during* the lead capture trap. | ✅ |
| ⭐️ **Supplemental** | **Graceful Refusals:** Safely aborts lead capture if the user declines to share info. | ✅ |
| ⭐️ **Supplemental** | **Python Fallbacks:** Uses strict Regex validation if LLM entity extraction fails. | ✅ |
---

## Tech Stack

- Python 3.11  
- LangGraph  
- LangChain  
- Streamlit  
- FAISS  
- Sentence Transformers  

> Note: Dependencies were developed and tested in a Python 3.11 environment.

---

## Running Locally

1. Clone the repository and navigate to the project folder  
2. Create and activate a virtual environment  
3. Install dependencies from `requirements.txt`  
4. Create a `.env` file in the root directory and add your API key:
```
OPENAI_API_KEY=your_api_key_here
```
>Note: Even though the variable is named OPENAI, the agent is configured to use OpenRouter's endpoint
5. Run the application:

```bash
streamlit run app.py
```
## Architecture Overview

The system is built using **LangGraph**, modeling the conversation as a deterministic state machine rather than relying on a traditional, less predictable LLM agent loop. This structured approach enforces clear control over the workflow, ensuring the agent cannot skip steps or trigger lead capture without completing the required data collection.

Each interaction begins with a lightweight routing node that classifies user intent and directs the flow. Standard queries are handled through a **RAG pipeline**, where user inputs are rewritten to improve retrieval quality against a local FAISS vector store. When high-intent behavior is detected, the flow transitions into a dedicated lead-collection loop designed to gather user details in a controlled manner.

State is managed through a centralized `AgentState` TypedDict, which tracks conversation history, intent, and extracted fields (name, email, platform). Multi-turn memory is maintained using LangGraph’s `MemorySaver`, with a unique `thread_id` from the Streamlit frontend mapped directly to the backend state. This enables consistent context retention across the session without requiring external storage.

---

## Design Decisions

- **Query Rewriting for RAG**  
  Improves retrieval accuracy by aligning user queries with structured knowledge base content.

- **Combined classification and extraction**  
  Reduces LLM calls and avoids inconsistent intermediate states during lead collection.

- **Strict tool gating**  
  Prevents premature execution of the lead capture function.

---

## WhatsApp Integration (Approach)

A backend service (FastAPI or Flask) can be used to connect the agent with the WhatsApp Business API via webhooks.

**Flow:**
1. Incoming messages are received via a webhook  
2. The user's phone number is used as the `thread_id`  
3. The message is passed to the LangGraph agent  
4. The agent processes the request (intent → RAG or lead collection)  
5. The response is sent back via the WhatsApp API  
