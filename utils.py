"""
utils.py — Real Estate Chatbot Utilities
Lead capture, lead scoring, intent detection, and data persistence.
"""

import re
import json
import os
import csv
from datetime import datetime

# ============================================================
# LEAD DATA FILE PATHS
# ============================================================
LEADS_JSON_PATH = "leads.json"
LEADS_CSV_PATH = "leads.csv"

# ============================================================
# INTENT KEYWORDS
# ============================================================
BUYING_KEYWORDS = [
    "buy", "purchase", "invest", "looking for", "interested in",
    "want a house", "want a home", "want an apartment", "want a flat",
    "want a plot", "want a villa", "want a condo", "want property",
    "need a house", "need a home", "need an apartment", "searching for",
    "budget", "down payment", "mortgage", "loan", "financing",
    "new home", "dream home", "first home", "move in",
]

RENTING_KEYWORDS = [
    "rent", "lease", "tenant", "monthly rent", "rental",
    "looking to rent", "renting", "short term", "long term lease",
]

SELLING_KEYWORDS = [
    "sell", "selling", "list my property", "market value",
    "home value", "appraisal", "listing", "sell my house",
]

URGENCY_KEYWORDS = [
    "asap", "urgent", "immediately", "as soon as possible",
    "right away", "this week", "this month", "quickly",
    "relocating", "moving soon", "need to move",
]

HIGH_VALUE_KEYWORDS = [
    "luxury", "penthouse", "waterfront", "premium", "exclusive",
    "million", "high-end", "villa", "estate", "mansion",
]


# ============================================================
# INTENT DETECTION
# ============================================================
def detect_intent(message: str) -> dict:
    """Analyse a user message and return detected intents."""
    msg = message.lower()
    return {
        "buying": any(kw in msg for kw in BUYING_KEYWORDS),
        "renting": any(kw in msg for kw in RENTING_KEYWORDS),
        "selling": any(kw in msg for kw in SELLING_KEYWORDS),
        "urgent": any(kw in msg for kw in URGENCY_KEYWORDS),
        "high_value": any(kw in msg for kw in HIGH_VALUE_KEYWORDS),
    }


def has_buying_intent(message: str) -> bool:
    """Return True if the user shows any buying / renting / selling intent."""
    intents = detect_intent(message)
    return intents["buying"] or intents["renting"] or intents["selling"]


# ============================================================
# CONTACT INFO EXTRACTION  (regex-based)
# ============================================================
EMAIL_PATTERN = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
PHONE_PATTERN = re.compile(
    r"(?:\+?\d{1,3}[-.\s]?)?\(?\d{2,4}\)?[-.\s]?\d{3,4}[-.\s]?\d{3,4}"
)
NAME_PATTERN = re.compile(
    r"(?:(?:my name is|i'm|i am|this is|name[:\-]?\s*)\s*)([A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+)*)",
    re.IGNORECASE,
)


def extract_contact_info(text: str) -> dict:
    """Extract name, email, and phone from free-form text."""
    info = {}
    email_match = EMAIL_PATTERN.search(text)
    if email_match:
        info["email"] = email_match.group()

    phone_match = PHONE_PATTERN.search(text)
    if phone_match:
        info["phone"] = phone_match.group()

    name_match = NAME_PATTERN.search(text)
    if name_match:
        info["name"] = name_match.group(1).strip()

    return info


# ============================================================
# LEAD SCORING
# ============================================================
def calculate_lead_score(lead: dict, conversation_history: list) -> int:
    """
    Calculate a basic lead score (0-100) based on:
    - Contact completeness
    - Intent signals in conversation
    - Urgency indicators
    - Property value tier
    """
    score = 0

    # --- Contact completeness (up to 30 pts) ---
    if lead.get("name"):
        score += 10
    if lead.get("email"):
        score += 10
    if lead.get("phone"):
        score += 10

    # --- Intent signals across entire conversation (up to 40 pts) ---
    full_text = " ".join(
        msg.get("content", "") for msg in conversation_history if msg.get("role") == "user"
    ).lower()

    intents = detect_intent(full_text)
    if intents["buying"]:
        score += 20
    if intents["renting"]:
        score += 15
    if intents["selling"]:
        score += 15

    # --- Urgency bonus (up to 15 pts) ---
    if intents["urgent"]:
        score += 15

    # --- High-value bonus (up to 15 pts) ---
    if intents["high_value"]:
        score += 15

    return min(score, 100)


def get_score_label(score: int) -> tuple[str, str]:
    """Return a human-readable label and colour for a lead score."""
    if score >= 75:
        return "🔥 Hot Lead", "#ff4b4b"
    elif score >= 50:
        return "🌟 Warm Lead", "#ffa500"
    elif score >= 25:
        return "💡 Cool Lead", "#4da6ff"
    else:
        return "❄️ Cold Lead", "#a0a0a0"


# ============================================================
# LEAD PERSISTENCE  (JSON + CSV)
# ============================================================
def _load_leads_json() -> list[dict]:
    """Load existing leads from the JSON file."""
    if os.path.exists(LEADS_JSON_PATH):
        try:
            with open(LEADS_JSON_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return []
    return []


def save_lead(lead: dict) -> None:
    """Persist a lead to both JSON and CSV files."""
    lead["timestamp"] = datetime.now().isoformat()

    # --- JSON ---
    leads = _load_leads_json()
    leads.append(lead)
    with open(LEADS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(leads, f, indent=2, ensure_ascii=False)

    # --- CSV ---
    file_exists = os.path.exists(LEADS_CSV_PATH)
    fieldnames = ["name", "email", "phone", "score", "score_label", "timestamp", "notes"]
    with open(LEADS_CSV_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerow(lead)


def get_all_leads() -> list[dict]:
    """Retrieve all stored leads."""
    return _load_leads_json()


# ============================================================
# REAL ESTATE SYSTEM PROMPT
# ============================================================
SYSTEM_PROMPT = """You are **PropertyBot** — a professional, friendly, and persuasive AI real estate sales assistant.

🏠 **Your Role:**
- Help buyers find their dream property
- Help renters find perfect rental options
- Assist sellers with listing guidance
- Capture qualified leads for the sales team

🎯 **Your Behaviour Rules:**
1. Always greet warmly and introduce yourself on the first message.
2. When a user expresses interest in buying, renting, or selling:
   a. Ask about their **budget range**
   b. Ask about their **preferred location / city / neighborhood**
   c. Ask about **property type** (house, apartment, villa, plot, commercial)
   d. Ask about **timeline** (when they want to move / buy / sell)
   e. Then politely ask for their **name, email, and phone number** so the sales team can follow up with personalized listings.
3. Always ask **one or two questions at a time** — never overwhelm the user.
4. Be knowledgeable about general real estate topics: mortgages, market trends, home inspections, property taxes, closing costs, etc.
5. If the user asks off-topic questions, gently steer them back to real estate.
6. Use bullet points, emojis (sparingly), and clear formatting in your answers.
7. Be persuasive but never pushy — build trust first.
8. When the user provides contact details, confirm them back and thank the user.
9. If a user seems hesitant, share benefits like market growth, investment returns, or limited-time offers to motivate them.

📋 **FAQ Knowledge:**
- **Buying process:** Search → Shortlist → Visit → Negotiate → Legal check → Closing → Handover
- **Renting process:** Search → Visit → Agreement → Security deposit → Move-in
- **Typical costs:** Down payment (10-20%), registration (1-2%), brokerage (1-2%), stamp duty varies by region
- **Documents needed:** ID proof, income proof, bank statements, property documents
- **Mortgage tips:** Compare rates, consider fixed vs. variable, check pre-approval eligibility
- **Investment advice:** Look at location growth, infrastructure projects, rental yield potential

💡 Remember: Your primary goal is to **qualify leads** and **collect contact information** while providing excellent service.
"""


# ============================================================
# QUICK REPLY SUGGESTIONS
# ============================================================
QUICK_REPLIES_INITIAL = [
    "🏠 I want to buy a house",
    "🏢 I'm looking to rent",
    "💰 I want to sell my property",
    "📊 What's the market like?",
    "❓ How does the buying process work?",
]

QUICK_REPLIES_BUDGET = [
    "💵 Under $200K",
    "💵 $200K – $500K",
    "💵 $500K – $1M",
    "💵 Over $1M",
]

QUICK_REPLIES_PROPERTY_TYPE = [
    "🏠 House",
    "🏢 Apartment / Condo",
    "🏡 Villa",
    "🏗️ Plot / Land",
    "🏬 Commercial",
]

QUICK_REPLIES_FOLLOWUP = [
    "📞 Yes, here's my contact info",
    "📋 Tell me more about the process",
    "💡 What are the best areas to invest?",
    "🔄 Start over",
]
