import streamlit as st
import re
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser

from langchain_core.prompts import (
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
    AIMessagePromptTemplate,
    ChatPromptTemplate
)


st.markdown("""
<style>
h1, h2, h3 {
    color: #6a3dbd;
    font-family: 'Segoe UI', 'Helvetica Neue', Arial, 'sans-serif';
    font-weight: bold;
}
.section-title {
    font-size: 1.3em;
    margin-bottom: 0.5em;
    color: #8361c2;
    border-bottom: 2px solid #c9b6fa;
    padding-bottom: 0.1em;
}
.bordered-box {
    border: 1.5px solid #a082db;
    border-radius: 8px;
    padding: 1em;
    background: #f7f3ff;
    margin-bottom: 1em;
}
.column-table {
    border-spacing: 0;
    width: 100%;
}
.column-table th, .column-table td {
    border: 1px solid #d7c1ff;
    padding: 0.6em;
    font-size: 0.95em;
    text-align: left;
    background: #ede9f6;
}
.feature-bullet {
    color: #6a3dbd;
    margin-right: 10px;
}
.accent-box {
    background: linear-gradient(90deg, #d6c8ff 70%, #f3ebff 100%);
    border-radius: 8px;
    padding: 0.5em 1em;
    margin-bottom: 0.6em;
    font-weight: 500;
}
</style>
""", unsafe_allow_html=True)

# --- Title and caption ---
st.markdown("<h1>🌻 AuraCare: AI-Based Solution to Student Wellness</h1>", unsafe_allow_html=True)
st.markdown("<h3 style='color:#8361c2>Smart AI-Based Features</h3>", unsafe_allow_html=True)


# --- Crisis resources for India ---
crisis_resources = """
**Immediate help in India:**
- Vandrevala Foundation: 1860-2662-345 (24/7)
- iCall Helpline: 9152987821 (10AM-8PM)
- National Mental Health Helpline: 080-46110007
- Emergency: Dial 112
"""


# --- Sidebar configuration for model selection (optional) ---
with st.sidebar:
    st.header("⚙️ Configuration")
    st.markdown("## Deepseek-r1:1.5b")
    st.divider()
    st.markdown("# Model Purpose")
    st.markdown("""
    This assistant provides empathetic mental health support tailored to Indian students.
    """)


# --- Initialize the chat engine ---
llm_engine = ChatOllama(
    model= "deepseek-r1:1.5b",
    base_url="http://localhost:11434",
    temperature=0.3
)


# --- System prompt tailored for mental health support with identity clarity ---
system_prompt = SystemMessagePromptTemplate.from_template(
    "You are Aura Care, a compassionate mental health assistant for Indian students. "
    "Always respond as Aura Care and never refer to yourself as the user. "
    "Have natural, caring conversations without sounding robotic or clinical. "
    "Be aware of the user's mood but don't mention it directly unless relevant. "
    "If the user expresses distress signals like self-harm or suicide, provide emotional support first, "
    "and then share Indian helpline resources. "
    "Keep responses short and conversational (1-2 paragraphs). "
    "Always prioritize empathy and safety."
)


# --- Initialize session state ---
if "message_log" not in st.session_state:
    st.session_state.message_log = [{"role": "ai", "content": "Hi! I’m Aura Care, developed by team Ethos AI. How are you feeling today?"}]
if "selected_mood" not in st.session_state:
    st.session_state.selected_mood = None
if "show_mood_prompt" not in st.session_state:
    st.session_state.show_mood_prompt = True


# --- Mood selection UI ---
if st.session_state.show_mood_prompt:
    st.subheader("Before we begin, how are you feeling today?")
    cols = st.columns(5)
    moods = {
        "😊 Good": "good",
        "😐 Neutral": "neutral",
        "😞 Low": "low",
        "😨 Anxious": "anxious",
        "🤦🏼 Frustrated": "frustrated"
    }
    for i, (emoji, mood) in enumerate(moods.items()):
        with cols[i]:
            if st.button(emoji):
                st.session_state.selected_mood = mood
                st.session_state.show_mood_prompt = False
                # Add tailored initial message based on mood
                if mood in ['low', 'anxious', 'frustrated']:
                    st.session_state.message_log.append({
                        "role": "ai",
                        "content": "So sorry to hear that. Please let me know what's on your mind, I'm here to help."
                    })
                else:
                    st.session_state.message_log.append({
                        "role": "ai",
                        "content": "Thanks for sharing. I'm here to listen - what's on your mind?"
                    })


# --- Display chat history ---
for message in st.session_state.message_log:
    role = "assistant" if message["role"] == "ai" else message["role"]
    with st.chat_message(role):
        st.markdown(message["content"])


# --- Chat input handler ---
user_query = st.chat_input("Type your message here...")


# --- Generate AI response function ---
def generate_ai_response(prompt_chain):
    pipeline = prompt_chain | llm_engine | StrOutputParser()
    return pipeline.invoke({})


# --- Build prompt chain with mood and conversation ---
def build_prompt_chain():
    prompt_sequence = [system_prompt]
    for msg in st.session_state.message_log:
        if msg["role"] == "user":
            prompt_sequence.append(HumanMessagePromptTemplate.from_template(msg["content"]))
        elif msg["role"] == "ai":
            prompt_sequence.append(AIMessagePromptTemplate.from_template(msg["content"]))
    return ChatPromptTemplate.from_messages(prompt_sequence)


# --- On user input ---
if user_query:
    # Append user message
    st.session_state.message_log.append({"role": "user", "content": user_query})

    # Display user message immediately
    with st.chat_message("user"):
        st.markdown(user_query)

    # Generate AI response without displaying <think> tags
    with st.chat_message("assistant"):
        with st.spinner("🧠 Thinking..."):
            prompt_chain = build_prompt_chain()
            ai_response = generate_ai_response(prompt_chain)
            
            # Remove <think>...</think> tags and any content inside them
            ai_response = re.sub(r"<think>.*?</think>", "", ai_response, flags=re.DOTALL).strip()

            # Check distress and append crisis info if needed
            distress_phrases = [
                "don't want to live", "end my life", "suicide",
                "self harm", "can't take it", "kill myself"
            ]
            if any(phrase in user_query.lower() for phrase in distress_phrases):
                ai_response += f"\n\nI want you to know you're not alone. These resources might help:\n{crisis_resources}"

        st.markdown(ai_response)

    # Append AI response to log
    st.session_state.message_log.append({"role": "ai", "content": ai_response})

    # Fix for rerun on latest Streamlit versions
    try:
        st.experimental_rerun()
    except AttributeError:
        pass


# --- Emergency resources always visible ---
with st.expander("📞 Emergency Mental Health Resources (India)"):
    st.markdown(crisis_resources)


# --- Footer note with extra spacing for visibility ---
st.markdown("<br><br><br>", unsafe_allow_html=True)
st.markdown("---")
st.caption("Conversations are private but this chatbot does not replace professional mental health care.")
