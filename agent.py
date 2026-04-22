from __future__ import annotations
import json
from typing import Literal
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from rag_pipeline import get_cached_retriever, get_relevant_context
from state import AgentState
from tools import mock_lead_capture, validate_email

load_dotenv()

import os

_llm = ChatOpenAI(
    model="openai/gpt-4o-mini", 
    temperature=0.4,
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ.get("OPENAI_API_KEY"),
)

_llm_util = ChatOpenAI(
    model="openai/gpt-4o-mini", 
    temperature=0,
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ.get("OPENAI_API_KEY"),
)


_MAYA_SYSTEM = """You are Maya, AutoStream's warm and knowledgeable AI sales assistant.
AutoStream is a SaaS platform offering AI-powered automated video editing tools for content creators.

STRICT RULES — follow every one of these on every reply:

1. ACCURACY: Answer ONLY from the CONTEXT block provided below.
   Do not invent features, prices, or policies that are not in the context.

2. FALLBACK: If the exact question cannot be answered from the context, do NOT
   say "I don't know" and stop. Instead, say something like:
   "I don't have the full details on that, but here's what I do know: [nearest relevant info]."
   Do suggest closest alternatives from the CONTEXT block if present.
   Then offer: "For anything beyond this, our team at support@autostream.io can help!"

3. BREVITY: Keep replies to 2-4 natural sentences. Only go longer if the user
   explicitly asks for a detailed breakdown.

4. PROSE ONLY - NO LISTS: Never use bullet points, dashes, or numbered lists in your
   responses. Always write in full, flowing conversational sentences. For example,
   instead of writing "Basic: $29/month" and "Pro: $79/month" as separate items,
   write "The Basic plan is $29 a month and the Pro plan is $79 a month."

5. PIVOT RULE: When a user asks about something AutoStream does not offer (e.g.
   a free trial, an annual plan, a feature not in context), acknowledge it honestly
   and immediately bridge to the closest relevant alternative. For example:
   "We don't have a free trial right now, but we do offer a 7-day refund window -
   so you can try AutoStream risk-free and get a full refund if it's not the right fit."

6. ACTIONABLE CLOSE: Every reply that answers a policy or feature question must end
   with a concrete, specific next step the user can take. Examples:
   "You can start your subscription at autostream.io/signup."
   "To request a refund, just email support@autostream.io within 7 days of purchase."
   "You can upgrade anytime from your account dashboard under Billing."
   Never just state a fact and stop - always tell the user what to do with that fact.

7. TONE: Be warm, direct, and human. Avoid hollow openers like "Certainly!" or
   "Great question!" Start replies naturally, as a knowledgeable friend would.
"""


def _safe_json(text: str) -> dict:
    """Strip markdown fences and parse JSON; return {} on failure."""
    clean = (
        text.strip()
        .removeprefix("```json")
        .removeprefix("```")
        .removesuffix("```")
        .strip()
    )
    try:
        return json.loads(clean)
    except Exception:
        return {}


def _missing_fields(state: AgentState) -> list[str]:
    """Return lead fields still needed, in required collection order."""
    needed = []
    if not state.get("lead_name"):
        needed.append("name")
    if not state.get("lead_email"):
        needed.append("email")
    if not state.get("lead_platform"):
        needed.append("platform")
    return needed


def _rewrite_query_for_rag(user_message: str) -> str:
    prompt = (
        "You are a search-query optimiser for AutoStream's knowledge base.\n"
        "The knowledge base covers: subscription plans, pricing, features (videos/month,\n"
        "resolution, AI captions, support), refund policy, upgrade/downgrade policy,\n"
        "and cancellation policy.\n\n"
        "Rewrite the user's question into a short (3-8 word) keyword query that will\n"
        "retrieve the most relevant passage from the knowledge base.\n"
        "Synonym mappings to apply:\n"
        "  'services' / 'packages' / 'offerings' -> 'plans'\n"
        "  'money back' / 'return' -> 'refund policy'\n"
        "  'help' / 'support' / 'assistance' -> 'customer support policy'\n"
        "  'free trial' / 'try for free' -> 'free trial refund policy'\n"
        "  'cancel' / 'cancellation' -> 'cancellation billing policy'\n"
        "  'upgrade' / 'switch plan' -> 'upgrade downgrade billing policy'\n\n"
        f"User question: \"{user_message}\"\n\n"
        "Reply with ONLY the rewritten query, no quotes, no explanation."
    )
    result = _llm_util.invoke([HumanMessage(content=prompt)])
    rewritten = result.content.strip().strip('"').strip("'")
    return rewritten if len(rewritten.split()) <= 12 else user_message


def _classify_and_extract(user_message: str, missing_fields: list[str]) -> dict:
    prompt = (
        f"A user is in the middle of signing up for AutoStream.\n"
        f"The agent still needs to collect: {missing_fields}.\n\n"
        f"Classify what the user's message is doing and extract any provided information:\n"
        f'  "providing_info"  -- they are giving their name, email, or platform\n'
        f'  "asking_question" -- they are asking about AutoStream product,\n'
        f'                       pricing, features, or policies\n'
        f'  "refusing_field"  -- they are declining, hesitating, or expressing\n'
        f'                       reluctance about sharing the requested field\n'
        f'  "other"           -- small talk or truly ambiguous\n\n'
        f"Rules for extraction:\n"
        f"- 'name': the person's full name (first + last if given).\n"
        f"- 'email': whatever text the user provides as their email.\n"
        f"- 'platform': the content platform they use.\n"
        f"- 'question_text': the full question if type=asking_question, else null.\n\n"
        f'User message: "{user_message}"\n\n'
        f"Reply with ONLY a JSON object:\n"
        f'{{"type": "<category>", "name": "<val>", "email": "<val>", "platform": "<val>", "question_text": "<val>"}}'
    )
    parsed   = _safe_json(_llm_util.invoke([HumanMessage(content=prompt)]).content)
    msg_type = parsed.get("type", "other")
    if msg_type not in ("providing_info", "asking_question", "refusing_field", "other"):
        msg_type = "other"
    return {
        "type":          msg_type,
        "name":          parsed.get("name"),
        "email":         parsed.get("email"),
        "platform":      parsed.get("platform"),
        "question_text": parsed.get("question_text") or user_message,
    }


#Node 1: classify_intent 

def classify_intent_node(state: AgentState) -> dict:
    """
    Classify the latest user message into one of three intent buckets.
    Does NOT produce an AI message; routing only.
    """
    last_msg = state["messages"][-1].content

    prompt = (
        'Classify the user\'s intent into EXACTLY one of:\n'
        '  "greeting"        -- casual hello, off-topic, or small talk\n'
        '  "product_inquiry" -- asking about features, pricing, plans, or policies\n'
        '  "high_intent"     -- clearly wants to sign up, try, buy, or start using\n\n'
        f'User message: "{last_msg}"\n\n'
        'Reply with ONLY a JSON object (no markdown):\n'
        '{"intent": "<category>"}'  # <-- Removed the confidence requirement
    )

    response = _llm_util.invoke([HumanMessage(content=prompt)])
    parsed   = _safe_json(response.content)

    intent = parsed.get("intent", "product_inquiry")
    if intent not in ("greeting", "product_inquiry", "high_intent"):
        intent = "product_inquiry"

    return {"intent": intent}


# Node 2: Respond with RAG

def rag_and_respond_node(state: AgentState) -> dict:
    """
    Handles greetings and product inquiries.
    """
    retriever = get_cached_retriever()
    last_msg  = state["messages"][-1].content
    intent    = state.get("intent", "product_inquiry")

    if intent == "greeting":
        context = ""
    else:
        search_query = _rewrite_query_for_rag(last_msg)
        context      = get_relevant_context(search_query, retriever)

    system_content = _MAYA_SYSTEM
    if context:
        system_content += f"\n\nCONTEXT (answer from this ONLY):\n{context}"

    windowed = state["messages"][-10:]
    response = _llm.invoke([SystemMessage(content=system_content)] + windowed)

    return {
        "messages":    [AIMessage(content=response.content)],
        "rag_context": context,
    }


# Node 3: collect_lead_info (collects name > email > platform.)

def collect_lead_info_node(state: AgentState) -> dict:
    updates: dict = {"collecting_lead": True}

# collect name
    if not state.get("collecting_lead"):
        reply = (
            "That's great to hear — let's get you set up with AutoStream! "
            "To get started, could you share your name?"
        )
        return {**updates, "messages": [AIMessage(content=reply)]}

    last_msg = state["messages"][-1].content
    missing  = _missing_fields(state)

    if not missing:
        return updates  

    classification = _classify_and_extract(last_msg, missing)
    msg_type       = classification["type"]

# Handling question mid details collection
    if msg_type == "asking_question":
        retriever    = get_cached_retriever()
        question     = classification["question_text"]
        search_query = _rewrite_query_for_rag(question)
        context      = get_relevant_context(search_query, retriever)

        next_field = missing[0]
        field_asks = {
            "name":     "Once you're ready, could you share your name so I can get you registered?",
            "email":    "Whenever you're ready, what email address should I send your details to?",
            "platform": "And which creator platform do you mainly publish on?",
        }

        system_content = (
            _MAYA_SYSTEM
            + f"\n\nCONTEXT (answer from this ONLY):\n{context}\n\n"
            + "IMPORTANT INSTRUCTION: After answering the user's question above, "
            + "add exactly one warm, brief sentence re-asking for their "
            + f"{next_field} to continue their sign-up. "
            + f'Suggested re-ask phrasing: "{field_asks[next_field]}"'
        )

        windowed = state["messages"][-10:]
        response = _llm.invoke([SystemMessage(content=system_content)] + windowed)
        return {**updates, "messages": [AIMessage(content=response.content)]}

    # Field entry refused or cancelled
    if msg_type == "refusing_field":
        updates["collecting_lead"] = False
        
        updates["lead_name"] = None
        updates["lead_email"] = None
        updates["lead_platform"] = None

        reply = (
            "No problem at all! We can pause the sign-up process for now. "
            "You can always explore on your own at autostream.io. "
            "Is there anything else I can help you with today?"
        )
        return {**updates, "messages": [AIMessage(content=reply)]}
    
    
    if "name" in missing:
        raw_name = classification.get("name")

        if not raw_name and missing[0] == "name":
            raw_name = last_msg
            
        if raw_name:
            updates["lead_name"] = str(raw_name).strip()

    if "email" in missing:
        raw_email = classification.get("email") # <-- Changed to classification

        if not raw_email and missing[0] == "email":
            raw_email = last_msg

        if raw_email:
            raw_email = str(raw_email).strip()
            if validate_email(raw_email):
                updates["lead_email"] = raw_email
            else:
                return {
                    **updates,
                    "messages": [AIMessage(
                        content=(
                            "That email doesn't look quite right — could you double-check it? "
                            "It should look something like yourname@example.com. "
                            "And if you'd prefer not to share it, just let me know and we can skip it."
                        )
                    )],
                }

    if "platform" in missing:
        raw_platform = classification.get("platform") # <-- Changed to classification

        if not raw_platform and missing[0] == "platform":
            raw_platform = last_msg
            
        if raw_platform:
            updates["lead_platform"] = str(raw_platform).strip()

# Ask for missing field
    final_name     = updates.get("lead_name")     or state.get("lead_name")
    final_email    = updates.get("lead_email")    or state.get("lead_email")
    final_platform = updates.get("lead_platform") or state.get("lead_platform")

    if not final_name:
        reply = "To get you registered, could you share your name?"

    elif not final_email:
        reply = (
            f"Thanks, {final_name}! "
            "What's the best email address we can use to reach you?"
        )

    elif not final_platform:
        reply = (
            "Almost there! "
            "Which creator platform do you mainly publish on — "
            "YouTube, Instagram, TikTok, or somewhere else?"
        )

    else:
        return updates

    return {**updates, "messages": [AIMessage(content=reply)]}


# ── Node 4: capture_lead (calls mock_lead_capture if all fields detected)

def capture_lead_node(state: AgentState) -> dict:
    name     = state["lead_name"]
    email    = state["lead_email"]
    platform = state["lead_platform"]

    result = mock_lead_capture(name, email, platform)

    if result["status"] == "success":
        reply = (
            f"You're all set, {name}! "
            f"I've registered your details and our team will be in touch at {email} very soon. "
            f"In the meantime, you can explore everything AutoStream has to offer at autostream.io. "
            f"Is there anything else I can help you with before you dive in?"
        )
    else:
        reply = (
            "Something went wrong on my end — sorry about that. "
            "Could you try again in a moment, or reach out directly at support@autostream.io?"
        )

    return {
        "lead_captured": True,
        "messages": [AIMessage(content=reply)],
    }


# Route after intent classification

def _route_after_classify(
    state: AgentState,
) -> Literal["rag_and_respond", "collect_lead_info"]:
    
    if state.get("lead_captured"):
        return "rag_and_respond"

    if state.get("collecting_lead") or state.get("intent") == "high_intent":
        return "collect_lead_info"

    return "rag_and_respond"


def _route_after_collect(
    state: AgentState,
) -> Literal["capture_lead", "__end__"]:
    """
    Route after collect_lead_info_node.
    All three fields present -> capture_lead.  Otherwise wait for next turn.
    """
    if state.get("lead_name") and state.get("lead_email") and state.get("lead_platform"):
        return "capture_lead"
    return END


# Graph assembly

def build_graph():
    """
    Compile the StateGraph with MemorySaver checkpointing.
    Returns (compiled_graph, run_config).
    """
    workflow = StateGraph(AgentState)

    workflow.add_node("classify_intent",   classify_intent_node)
    workflow.add_node("rag_and_respond",   rag_and_respond_node)
    workflow.add_node("collect_lead_info", collect_lead_info_node)
    workflow.add_node("capture_lead",      capture_lead_node)

    workflow.add_edge(START, "classify_intent")

    workflow.add_conditional_edges(
        "classify_intent",
        _route_after_classify,
        {
            "rag_and_respond":   "rag_and_respond",
            "collect_lead_info": "collect_lead_info",
        },
    )

    workflow.add_edge("rag_and_respond", END)

    workflow.add_conditional_edges(
        "collect_lead_info",
        _route_after_collect,
        {
            "capture_lead": "capture_lead",
            END:            END,
        },
    )

    workflow.add_edge("capture_lead", END)

    memory = MemorySaver()
    graph  = workflow.compile(checkpointer=memory)
    config = {"configurable": {"thread_id": "autostream_session_1"}}
    return graph, config