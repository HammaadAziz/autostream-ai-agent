import streamlit as st
import uuid
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from agent import build_graph

load_dotenv()

st.set_page_config(
    page_title="AutoStream Assistant",
    layout="centered"
)

st.title("AutoStream AI Sales Assistant")
st.caption("Maya is an AI Assitant, Your guide to AutoStream.")


if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "graph" not in st.session_state:
    with st.spinner("Waking up Maya..."):
        graph, _ = build_graph()
        st.session_state.graph = graph

# UI chat history seperate from lang graph's internal state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
    # Add a welcoming first message
    st.session_state.chat_history.append({
        "role": "assistant", 
        "content": "Hi there! 👋 I'm Maya from AutoStream. How can I help you elevate your video content today?"
    })

if "has_captured_lead" not in st.session_state:
    st.session_state.has_captured_lead = False


for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_input := st.chat_input("Ask about plans, pricing, or features..."):
    

    with st.chat_message("user"):
        st.markdown(user_input)
    st.session_state.chat_history.append({"role": "user", "content": user_input})

    config = {"configurable": {"thread_id": st.session_state.thread_id}}

    with st.chat_message("assistant"):
        with st.spinner("thinking..."):
            
            result = st.session_state.graph.invoke(
                {"messages": [HumanMessage(content=user_input)]}, 
                config
            )

            raw_reply = result["messages"][-1].content
            ai_reply = raw_reply.replace("$", r"\$")
            is_lead_captured = result.get("lead_captured", False)

            st.markdown(ai_reply)

# Lead Capture
            if is_lead_captured and not st.session_state.has_captured_lead:
                st.success(
                    f"**✅ Lead Successfully Captured!**\n\n"
                    f"**Name:** {result.get('lead_name')}\n\n"
                    f"**Email:** {result.get('lead_email')}\n\n"
                    f"**Platform:** {result.get('lead_platform')}"
                )
                st.session_state.has_captured_lead = True # Prevent duplicate banners

    st.session_state.chat_history.append({"role": "assistant", "content": ai_reply})