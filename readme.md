# AutoStream AI Sales Agent (Maya)

Maya is a conversational AI sales assistant built for a fictional SaaS product, **AutoStream** — a platform for automated video editing.

The agent:
- Answers product and pricing questions using a local knowledge base (RAG)
- Detects high-intent users
- Collects lead details (name, email, platform)
- Triggers a backend action only after all required data is captured

This project focuses on building a **stateful, controlled agent workflow**, rather than a free-form chatbot.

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

The agent is built using **LangGraph**, allowing the workflow to be modeled as a state machine instead of a simple LLM chain.

**Core components:**
- Intent classification  
- RAG-based response generation  
- Lead information collection  
- Tool execution  

State is managed through a central `AgentState` object that tracks:
- conversation history  
- detected intent  
- lead fields (name, email, platform)  

Multi-turn memory is handled using LangGraph’s `MemorySaver`, with a `thread_id` provided by the frontend.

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

This ensures persistent, stateful conversations for each user.