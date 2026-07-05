"""
Very small rule-based intent router.

For a 60-minute build, a regex/keyword router is the right tradeoff: it's
transparent, fast, needs no training data, and is easy to explain on camera.
In a production system this would likely be replaced by an LLM function-call /
tool-use step (see README tradeoffs section) - the rest of the app is written
so that swap only touches this one file.
"""
import re

EMPLOYEE_ID_RE = re.compile(r"\bE\d{3,6}\b", re.IGNORECASE)
TICKET_ID_RE = re.compile(r"\bTCK-\d+\b", re.IGNORECASE)

TICKET_KEYWORDS = [
    "raise a ticket", "create a ticket", "open a ticket", "log a ticket",
    "not working", "broken", "isn't working", "is not working", "report an issue",
    "reset my password", "reset password", "request access", "vpn issue",
    "laptop issue", "please help", "fix it", "having trouble",
]

TICKET_STATUS_KEYWORDS = ["ticket status", "check my ticket", "status of ticket", "check ticket"]

EMPLOYEE_LOOKUP_KEYWORDS = [
    "leave balance", "employee details", "who is employee", "details of employee",
    "manager of", "department of", "employee id",
]


def classify_intent(question: str):
    """
    Returns (intent, meta) where intent is one of:
    'create_ticket', 'check_ticket', 'fetch_employee', 'rag_qa'
    and meta is a dict of extracted entities (employee_id, ticket_id, etc.)
    """
    q_lower = question.lower()
    meta = {}

    ticket_id_match = TICKET_ID_RE.search(question)
    employee_id_match = EMPLOYEE_ID_RE.search(question)

    if any(kw in q_lower for kw in TICKET_STATUS_KEYWORDS) or (
        ticket_id_match and "status" in q_lower
    ):
        meta["ticket_id"] = ticket_id_match.group(0).upper() if ticket_id_match else None
        return "check_ticket", meta

    if any(kw in q_lower for kw in EMPLOYEE_LOOKUP_KEYWORDS) and employee_id_match:
        meta["employee_id"] = employee_id_match.group(0).upper()
        return "fetch_employee", meta

    if any(kw in q_lower for kw in TICKET_KEYWORDS):
        meta["employee_id"] = employee_id_match.group(0).upper() if employee_id_match else None
        meta["urgent"] = "urgent" in q_lower or "asap" in q_lower or "immediately" in q_lower
        return "create_ticket", meta

    return "rag_qa", meta
