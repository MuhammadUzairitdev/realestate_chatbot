"""
app.py — Real Estate AI Chatbot
Production-ready Streamlit application powered by Mistral AI & LangChain.
"""

import streamlit as st
from dotenv import load_dotenv
import os

from langchain_mistralai import ChatMistralAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.chat_history import InMemoryChatMessageHistory

from utils import (
    SYSTEM_PROMPT,
    QUICK_REPLIES_INITIAL,
    QUICK_REPLIES_BUDGET,
    QUICK_REPLIES_PROPERTY_TYPE,
    QUICK_REPLIES_FOLLOWUP,
    extract_contact_info,
    has_buying_intent,
    calculate_lead_score,
    get_score_label,
    save_lead,
    get_all_leads,
)

# ============================================================
# LOAD ENV
# ============================================================
load_dotenv()

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="PropertyBot — AI Real Estate Assistant",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CUSTOM CSS — Premium dark UI
# ============================================================
st.markdown(
    """
<style>
/* ── Import Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Global ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── Hide default Streamlit elements ── */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* ── Main container ── */
.main .block-container {
    padding-top: 1.5rem;
    padding-bottom: 1rem;
    max-width: 900px;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f1923 0%, #1a2736 100%);
    border-right: 1px solid rgba(255,255,255,0.06);
}
section[data-testid="stSidebar"] .stMarkdown h1,
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3 {
    color: #e8ecf1;
}
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] .stMarkdown li {
    color: #a8b8c8;
}

/* ── Chat message bubbles ── */
div[data-testid="stChatMessage"] {
    border-radius: 16px;
    margin-bottom: 0.6rem;
    padding: 0.85rem 1.1rem;
    animation: fadeSlideIn 0.35s ease-out;
    border: 1px solid rgba(255,255,255,0.04);
}
@keyframes fadeSlideIn {
    from { opacity: 0; transform: translateY(12px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* ── Chat input bar ── */
div[data-testid="stChatInput"] textarea {
    border-radius: 14px !important;
    border: 1px solid rgba(255,255,255,0.12) !important;
    font-size: 0.95rem;
    transition: border-color 0.25s ease;
}
div[data-testid="stChatInput"] textarea:focus {
    border-color: #4da6ff !important;
    box-shadow: 0 0 0 2px rgba(77,166,255,0.18) !important;
}

/* ── Quick reply buttons ── */
.quick-reply-btn button {
    border-radius: 24px !important;
    padding: 0.35rem 1rem !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    border: 1px solid rgba(77,166,255,0.35) !important;
    background: rgba(77,166,255,0.08) !important;
    color: #4da6ff !important;
    transition: all 0.25s ease !important;
    white-space: nowrap !important;
}
.quick-reply-btn button:hover {
    background: rgba(77,166,255,0.18) !important;
    border-color: #4da6ff !important;
    transform: translateY(-1px);
    box-shadow: 0 4px 14px rgba(77,166,255,0.15);
}

/* ── Lead card ── */
.lead-card {
    background: linear-gradient(135deg, rgba(77,166,255,0.08), rgba(124,58,237,0.08));
    border: 1px solid rgba(77,166,255,0.2);
    border-radius: 14px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.8rem;
    animation: fadeSlideIn 0.4s ease-out;
}
.lead-card h4 { margin: 0 0 0.4rem 0; color: #e8ecf1; }
.lead-card p  { margin: 0.15rem 0; color: #a8b8c8; font-size: 0.88rem; }

/* ── Score badge ── */
.score-badge {
    display: inline-block;
    padding: 0.2rem 0.75rem;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 600;
    margin-top: 0.3rem;
}

/* ── Hero header ── */
.hero-header {
    text-align: center;
    padding: 1.2rem 0 0.4rem 0;
}
.hero-header h1 {
    font-size: 2rem;
    font-weight: 700;
    background: linear-gradient(135deg, #4da6ff, #7c3aed);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem;
}
.hero-header p {
    font-size: 0.95rem;
    color: #8899aa;
    margin-top: 0;
}

/* ── Metric cards in sidebar ── */
.metric-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 12px;
    padding: 0.7rem 0.9rem;
    margin-bottom: 0.5rem;
    text-align: center;
}
.metric-card .metric-value {
    font-size: 1.6rem;
    font-weight: 700;
    color: #4da6ff;
}
.metric-card .metric-label {
    font-size: 0.75rem;
    color: #8899aa;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}
</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# SESSION STATE INITIALISATION
# ============================================================
def init_session_state():
    """Initialise all session state variables."""
    defaults = {
        "messages": [],                  # Chat history (role, content dicts)
        "chat_history": InMemoryChatMessageHistory(),  # LangChain message store
        "lead_data": {},                 # Current lead being captured
        "lead_saved": False,             # Whether current lead was persisted
        "intent_detected": False,        # Whether buying intent surfaced
        "show_quick_replies": "initial", # Which quick-reply set to show
        "api_key": os.getenv("MISTRAL_API_KEY", ""),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()


# ============================================================
# LLM FACTORY
# ============================================================
def get_llm(api_key: str) -> ChatMistralAI:
    """Return a configured ChatMistralAI instance."""
    return ChatMistralAI(
        model="mistral-large-latest",
        mistral_api_key=api_key,
        temperature=0.7,
        max_tokens=1024,
    )


# ============================================================
# MESSAGE HELPERS
# ============================================================
def build_langchain_messages() -> list:
    """Build the full message list for the LLM call (system + history)."""
    lc_messages = [SystemMessage(content=SYSTEM_PROMPT)]
    # Pull from LangChain's in-memory history
    lc_messages.extend(st.session_state.chat_history.messages)
    return lc_messages


def add_message(role: str, content: str):
    """Append a message to both UI display list and LangChain history."""
    st.session_state.messages.append({"role": role, "content": content})
    if role == "user":
        st.session_state.chat_history.add_user_message(content)
    else:
        st.session_state.chat_history.add_ai_message(content)


# ============================================================
# LEAD PROCESSING
# ============================================================
def process_lead_info(user_msg: str):
    """Extract any contact info from the user message and update lead_data."""
    info = extract_contact_info(user_msg)
    if info:
        st.session_state.lead_data.update(info)

    # If all three fields captured → save
    ld = st.session_state.lead_data
    if (
        ld.get("name")
        and ld.get("email")
        and ld.get("phone")
        and not st.session_state.lead_saved
    ):
        score = calculate_lead_score(ld, st.session_state.messages)
        label, _ = get_score_label(score)
        ld["score"] = score
        ld["score_label"] = label
        save_lead(ld)
        st.session_state.lead_saved = True


def check_intent(user_msg: str):
    """Flag when intent is first detected so we can adjust quick replies."""
    if not st.session_state.intent_detected and has_buying_intent(user_msg):
        st.session_state.intent_detected = True
        st.session_state.show_quick_replies = "budget"


# ============================================================
# GET AI RESPONSE
# ============================================================
def get_ai_response(api_key: str) -> str:
    """Send conversation to Mistral and return the assistant reply."""
    llm = get_llm(api_key)
    lc_messages = build_langchain_messages()
    response = llm.invoke(lc_messages)
    return response.content


# ============================================================
# SIDEBAR
# ============================================================
def render_sidebar():
    """Render the sidebar with settings & lead dashboard."""
    with st.sidebar:
        # ── Branding ──
        st.markdown("## 🏠 PropertyBot")
        st.markdown(
            "<p style='color:#8899aa;font-size:0.82rem;margin-top:-8px;'>"
            "AI Real Estate Assistant</p>",
            unsafe_allow_html=True,
        )
        st.divider()

        # ── API Key ──
        # st.markdown("### ⚙️ Settings")
        # api_input = st.text_input(
        #     "Mistral API Key",
        #     value=st.session_state.api_key,
        #     type="password",
        #     placeholder="Enter your Mistral API key…",
        #     help="Get your key at https://console.mistral.ai/",
        # )
        # if api_input:
        #     st.session_state.api_key = api_input

        # ── Clear chat ──
        if st.button("🗑️  Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.chat_history = InMemoryChatMessageHistory()
            st.session_state.lead_data = {}
            st.session_state.lead_saved = False
            st.session_state.intent_detected = False
            st.session_state.show_quick_replies = "initial"
            st.rerun()

        st.divider()

        # ── Lead Dashboard ──
        st.markdown("### 📊 Lead Dashboard")
        all_leads = get_all_leads()

        # Metrics
        total = len(all_leads)
        hot = sum(1 for l in all_leads if l.get("score", 0) >= 75)
        warm = sum(1 for l in all_leads if 50 <= l.get("score", 0) < 75)

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                f'<div class="metric-card"><div class="metric-value">{total}</div>'
                f'<div class="metric-label">Total</div></div>',
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f'<div class="metric-card"><div class="metric-value">{hot}</div>'
                f'<div class="metric-label">Hot 🔥</div></div>',
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f'<div class="metric-card"><div class="metric-value">{warm}</div>'
                f'<div class="metric-label">Warm 🌟</div></div>',
                unsafe_allow_html=True,
            )

        # Recent leads
        if all_leads:
            st.markdown("#### Recent Leads")
            for lead in reversed(all_leads[-5:]):
                label, color = get_score_label(lead.get("score", 0))
                st.markdown(
                    f"""<div class="lead-card">
                        <h4>{lead.get('name', 'Unknown')}</h4>
                        <p>📧 {lead.get('email', '—')}</p>
                        <p>📱 {lead.get('phone', '—')}</p>
                        <span class="score-badge" style="background:{color}22;color:{color};">{label} ({lead.get('score',0)})</span>
                    </div>""",
                    unsafe_allow_html=True,
                )

        # ── Current lead progress ──
        ld = st.session_state.lead_data
        if ld:
            st.divider()
            st.markdown("### 🎯 Current Lead")
            progress = sum(1 for k in ("name", "email", "phone") if ld.get(k)) / 3
            st.progress(progress, text=f"{int(progress*100)}% captured")
            if ld.get("name"):
                st.markdown(f"**Name:** {ld['name']}")
            if ld.get("email"):
                st.markdown(f"**Email:** {ld['email']}")
            if ld.get("phone"):
                st.markdown(f"**Phone:** {ld['phone']}")

        st.divider()
        st.markdown(
            "<p style='text-align:center;color:#556677;font-size:0.72rem;'>"
            "Powered by Mistral AI & LangChain</p>",
            unsafe_allow_html=True,
        )


# ============================================================
# QUICK REPLY BUTTONS
# ============================================================
def render_quick_replies():
    """Show contextual quick-reply suggestion buttons."""
    state = st.session_state.show_quick_replies

    if state == "initial":
        options = QUICK_REPLIES_INITIAL
    elif state == "budget":
        options = QUICK_REPLIES_BUDGET
    elif state == "property_type":
        options = QUICK_REPLIES_PROPERTY_TYPE
    elif state == "followup":
        options = QUICK_REPLIES_FOLLOWUP
    else:
        return

    cols = st.columns(len(options))
    for i, option in enumerate(options):
        with cols[i]:
            st.markdown('<div class="quick-reply-btn">', unsafe_allow_html=True)
            if st.button(option, key=f"qr_{state}_{i}", use_container_width=True):
                handle_user_input(option)
            st.markdown("</div>", unsafe_allow_html=True)


# ============================================================
# HANDLE USER INPUT  (central handler)
# ============================================================
def handle_user_input(user_input: str):
    """Process a user message end-to-end."""
    if not st.session_state.api_key:
        st.error("⚠️ Please enter your Mistral API key in the sidebar.")
        return

    # Append user message
    add_message("user", user_input)

    # Lead & intent processing
    process_lead_info(user_input)
    check_intent(user_input)

    # Advance quick-reply state
    state = st.session_state.show_quick_replies
    if state == "budget":
        st.session_state.show_quick_replies = "property_type"
    elif state == "property_type":
        st.session_state.show_quick_replies = "followup"
    elif state == "initial" and has_buying_intent(user_input):
        st.session_state.show_quick_replies = "budget"
    elif state == "followup":
        st.session_state.show_quick_replies = "followup"

    # Get AI response
    try:
        with st.spinner(""):
            ai_reply = get_ai_response(st.session_state.api_key)
        add_message("assistant", ai_reply)
    except Exception as e:
        error_msg = f"I apologize, but I encountered an error: {str(e)}"
        add_message("assistant", error_msg)

    st.rerun()


# ============================================================
# MAIN APP
# ============================================================
def main():
    render_sidebar()

    # ── Hero Header ──
    if not st.session_state.messages:
        st.markdown(
            """<div class="hero-header">
                <h1>🏠 PropertyBot</h1>
                <p>Your AI-powered real estate assistant — find, buy, rent, or sell with ease.</p>
            </div>""",
            unsafe_allow_html=True,
        )

    # ── Chat history ──
    for msg in st.session_state.messages:
        avatar = "🏠" if msg["role"] == "assistant" else "👤"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])

    # ── Lead saved confirmation ──
    if st.session_state.lead_saved:
        ld = st.session_state.lead_data
        score = ld.get("score", 0)
        label, color = get_score_label(score)
        st.success(
            f"✅ Lead captured! **{ld.get('name', '')}** — {label} (Score: {score}/100)"
        )

    # ── Quick replies ──
    render_quick_replies()

    # ── Chat input ──
    if user_input := st.chat_input("Type your message… e.g. 'I want to buy a house'"):
        handle_user_input(user_input)


# ============================================================
# ENTRY POINT
# ============================================================
if __name__ == "__main__":
    main()
