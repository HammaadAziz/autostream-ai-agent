from __future__ import annotations

from typing import Annotated

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class AgentState(TypedDict):
    # Conversation history 
    messages: Annotated[list[BaseMessage], add_messages]

    # Intent classification 
    intent: str           

    # Lead fields 
    lead_name:     str | None
    lead_email:    str | None
    lead_platform: str | None

    # Control flags
    collecting_lead: bool


    lead_captured: bool

    rag_context: str