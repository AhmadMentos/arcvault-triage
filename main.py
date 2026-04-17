"""
AI-Powered Customer Support Intake & Triage Pipeline
Groq API (llama-3.3-70b-versatile) — structured JSON classification per message
"""

import json
import os
import re
from datetime import datetime, timezone

from dotenv import load_dotenv
from groq import Groq

# ---------------------------------------------------------------------------
# 1. MESSAGES
# ---------------------------------------------------------------------------

MESSAGES = [
    {
        "id": "MSG-001",
        "source": "Email",
        "text": (
            "Hi, I tried logging in this morning and keep getting a 403 error. "
            "My account is arcvault.io/user/jsmith. This started after your update last Tuesday."
        ),
    },
    {
        "id": "MSG-002",
        "source": "Web Form",
        "text": (
            "We'd love to see a bulk export feature for our audit logs. "
            "We're a compliance-heavy org and this would save us hours every month."
        ),
    },
    {
        "id": "MSG-003",
        "source": "Support Portal",
        "text": (
            "Invoice #8821 shows a charge of $1,240 but our contract rate is $980/month. "
            "Can someone look into this?"
        ),
    },
    {
        "id": "MSG-004",
        "source": "Email",
        "text": (
            "I'm not sure if this is the right place to ask, but is there a way to set up SSO "
            "with Okta? We're evaluating switching our auth provider."
        ),
    },
    {
        "id": "MSG-005",
        "source": "Web Form",
        "text": (
            "Your dashboard stopped loading for us around 2pm EST. "
            "Checked our end — it's definitely on yours. Multiple users affected."
        ),
    },
]

# ---------------------------------------------------------------------------
# 2. ROUTING MAP
# ---------------------------------------------------------------------------

ROUTING_MAP = {
    "Bug Report":         "Engineering",
    "Feature Request":    "Product",
    "Billing Issue":      "Billing",
    "Technical Question": "IT/Security",
    "Incident/Outage":    "Engineering",
}

# ---------------------------------------------------------------------------
# 3. LLM PROMPT
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an expert customer-support triage agent.
Analyse the incoming support message and return ONLY a single JSON object — no markdown fences, no extra text.

Return EXACTLY this structure:
{
  "category": "<one of: Bug Report | Feature Request | Billing Issue | Technical Question | Incident/Outage>",
  "priority": "<one of: Low | Medium | High>",
  "confidence_score": <integer 0-100>,
  "core_issue": "<one sentence summarising the customer's problem>",
  "identifiers": ["<account IDs, invoice numbers, error codes, URLs, or ticket refs mentioned>"],
  "urgency_signal": "<one sentence capturing urgency cues, or 'None detected' if absent>",
  "human_summary": "<2-3 sentences for the receiving team explaining context and recommended action>"
}

Prioritisation rules:
- High   → service down, incident/outage, billing discrepancy > $500, security issue
- Medium → auth errors, bugs blocking work, billing confusion, partial outages
- Low    → feature requests, general how-to questions, minor UX feedback
"""


def classify_message(client: Groq, msg: dict) -> dict:
    user_content = (
        f"Source: {msg['source']}\n"
        f"Message: {msg['text']}"
    )

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_content},
        ],
        temperature=0.1,
        max_tokens=600,
    )

    raw = response.choices[0].message.content.strip()

    # Strip markdown fences if the model includes them
    json_match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not json_match:
        raise ValueError(f"No JSON in LLM response for {msg['id']}: {raw}")

    return json.loads(json_match.group())

# ---------------------------------------------------------------------------
# 4. ROUTING + ESCALATION LOGIC
# ---------------------------------------------------------------------------

def compute_routing_and_escalation(msg: dict, clf: dict) -> tuple[str, bool]:
    """
    Returns (routing_queue, escalation_flag).

    Escalation triggers:
      - confidence_score < 70
      - message text contains 'outage' or 'down for all users'
      - billing discrepancy > $500 (detected by billing category + High priority)
    """
    text_lower = msg["text"].lower()
    confidence = clf["confidence_score"]
    category   = clf["category"]

    escalate = False

    if confidence < 70:
        escalate = True

    if "outage" in text_lower or "down for all users" in text_lower or category == "Incident/Outage":
        escalate = True

    # Billing discrepancy: parse amounts from the message for MSG-003 type cases
    if category == "Billing Issue":
        amounts = [float(x.replace(",", "")) for x in re.findall(r"\$([0-9,]+(?:\.[0-9]+)?)", msg["text"])]
        if len(amounts) >= 2:
            discrepancy = abs(amounts[0] - amounts[1])
            if discrepancy > 500:
                escalate = True

    if escalate:
        routing_queue = "Escalation Queue"
    else:
        routing_queue = ROUTING_MAP.get(category, "Engineering")

    # Priority override: Incident/Outage always → High (applied in record assembly)
    return routing_queue, escalate

# ---------------------------------------------------------------------------
# 5. PIPELINE
# ---------------------------------------------------------------------------

def run_pipeline() -> list[dict]:
    load_dotenv()
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError("GROQ_API_KEY not found in environment / .env")

    client  = Groq(api_key=api_key)
    records = []

    print(f"\n{'='*64}")
    print("  ArcVault AI Intake & Triage Pipeline")
    print(f"  {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC")
    print(f"{'='*64}\n")

    for msg in MESSAGES:
        print(f"[→] {msg['id']} ({msg['source']}) — classifying ...")

        clf = classify_message(client, msg)

        # Apply Incident/Outage high-priority override
        priority = clf["priority"]
        if clf["category"] == "Incident/Outage":
            priority = "High"

        routing_queue, escalation_flag = compute_routing_and_escalation(msg, clf)

        record = {
            "message_id":       msg["id"],
            "source":           msg["source"],
            "text":             msg["text"],
            "category":         clf["category"],
            "priority":         priority,
            "confidence_score": clf["confidence_score"],
            "core_issue":       clf["core_issue"],
            "identifiers":      clf.get("identifiers", []),
            "urgency_signal":   clf.get("urgency_signal", "None detected"),
            "routing_queue":    routing_queue,
            "escalation_flag":  escalation_flag,
            "human_summary":    clf.get("human_summary", ""),
            "processed_at":     datetime.now(timezone.utc).isoformat(),
        }

        records.append(record)

        print(f"    Category   : {record['category']}")
        print(f"    Priority   : {record['priority']}  |  Confidence: {record['confidence_score']}%")
        print(f"    Queue      : {record['routing_queue']}")
        print(f"    Escalate   : {'YES' if escalation_flag else 'No'}\n")

    return records

# ---------------------------------------------------------------------------
# 6. OUTPUT
# ---------------------------------------------------------------------------

def write_output(records: list[dict], path: str = "output.json") -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    print(f"[✓] Results written to {path}\n")


def print_summary(records: list[dict]) -> None:
    W = {"id": 8, "src": 14, "cat": 22, "pri": 7, "conf": 5, "queue": 18, "esc": 5}

    header = (
        f"{'ID':<{W['id']}}  "
        f"{'Source':<{W['src']}}  "
        f"{'Category':<{W['cat']}}  "
        f"{'Priority':<{W['pri']}}  "
        f"{'Conf':>{W['conf']}}  "
        f"{'Queue':<{W['queue']}}  "
        f"{'Esc?':<{W['esc']}}"
    )
    divider = "─" * len(header)

    print(f"\n{'='*64}")
    print("  TRIAGE SUMMARY")
    print(f"{'='*64}")
    print(header)
    print(divider)

    for r in records:
        esc = "YES" if r["escalation_flag"] else "No"
        print(
            f"{r['message_id']:<{W['id']}}  "
            f"{r['source']:<{W['src']}}  "
            f"{r['category']:<{W['cat']}}  "
            f"{r['priority']:<{W['pri']}}  "
            f"{r['confidence_score']:>{W['conf']}}  "
            f"{r['routing_queue']:<{W['queue']}}  "
            f"{esc:<{W['esc']}}"
        )

    print(divider)

    escalated = sum(1 for r in records if r["escalation_flag"])
    print(f"\nTotal messages : {len(records)}")
    print(f"Escalated      : {escalated}")
    print(f"Auto-routed    : {len(records) - escalated}")

    from collections import Counter
    queue_counts = Counter(r["routing_queue"] for r in records)
    print("\nQueue distribution:")
    for queue, count in sorted(queue_counts.items()):
        bar = "█" * count
        print(f"  {queue:<20} {bar}  ({count})")

    print(f"\n{'='*64}\n")

    # Per-message detail
    print("CORE ISSUES & IDENTIFIERS")
    print("─" * 64)
    for r in records:
        ids_str = ", ".join(r["identifiers"]) if r["identifiers"] else "—"
        print(f"{r['message_id']}  {r['core_issue']}")
        print(f"         IDs: {ids_str}")
        print(f"         Urgency: {r['urgency_signal']}\n")


# ---------------------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    records = run_pipeline()
    write_output(records, "output.json")
    print_summary(records)
