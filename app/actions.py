"""
Business actions the assistant can perform.

Tickets are stored in-memory (a real system would use Postgres/Jira/ServiceNow
etc. - swapping the storage backend only requires editing this file, since
main.py only calls the functions below).
"""
import json
import os
import uuid
from datetime import datetime

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
EMPLOYEES_PATH = os.path.join(DATA_DIR, "employees.json")

with open(EMPLOYEES_PATH, "r", encoding="utf-8") as f:
    EMPLOYEES = json.load(f)

# in-memory mock ticket "database"
TICKETS = {}
_ticket_counter = 1000


def create_ticket(question: str, meta: dict) -> dict:
    global _ticket_counter
    _ticket_counter += 1
    ticket_id = f"TCK-{_ticket_counter}"

    # Guardrail-with-grace: even if we couldn't pin down specifics (no employee
    # id, vague description), we still log the ticket rather than failing hard,
    # but we flag it so a human agent knows to follow up for clarification.
    needs_clarification = meta.get("employee_id") is None

    ticket = {
        "ticket_id": ticket_id,
        "description": question,
        "employee_id": meta.get("employee_id"),
        "priority": "urgent" if meta.get("urgent") else "normal",
        "status": "open",
        "needs_clarification": needs_clarification,
        "created_at": datetime.utcnow().isoformat() + "Z",
    }
    TICKETS[ticket_id] = ticket

    message = (
        f"I've logged support ticket {ticket_id} "
        f"(priority: {ticket['priority']}). "
    )
    if needs_clarification:
        message += (
            "I couldn't identify your employee ID from the message, so I've "
            "flagged the ticket for follow-up - please reply with your employee "
            "ID and a bit more detail so IT can act on it faster."
        )
    else:
        message += "IT support will follow up based on the SLA for this priority level."

    return {"message": message, "ticket": ticket}


def check_ticket_status(ticket_id: str) -> dict:
    if not ticket_id:
        return {
            "message": "Please provide a ticket ID (format TCK-1234) so I can look up its status.",
            "ticket": None,
        }
    ticket = TICKETS.get(ticket_id.upper())
    if not ticket:
        return {
            "message": f"I couldn't find a ticket with ID {ticket_id}. "
                       "Please double check the ID.",
            "ticket": None,
        }
    return {
        "message": f"Ticket {ticket['ticket_id']} is currently '{ticket['status']}' "
                   f"(priority: {ticket['priority']}, created {ticket['created_at']}).",
        "ticket": ticket,
    }


def fetch_employee(employee_id: str) -> dict:
    if not employee_id:
        return {
            "message": "Please provide an employee ID (format E1001) to look up details.",
            "employee": None,
        }
    record = EMPLOYEES.get(employee_id.upper())
    if not record:
        return {
            "message": f"I couldn't find an employee with ID {employee_id}.",
            "employee": None,
        }
    message = (
        f"{record['name']} ({employee_id.upper()}) is a {record['role']} in "
        f"{record['department']}, reporting to {record['manager']}. "
        f"Current leave balance: {record['leave_balance_days']} days."
    )
    return {"message": message, "employee": {**record, "employee_id": employee_id.upper()}}
