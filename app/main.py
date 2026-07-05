"""
Enterprise AI Assistant - FastAPI app.

POST /ask  -> routes the question to either a business action (create ticket,
              check ticket status, fetch employee info) or a RAG-based Q&A
              flow over company policy documents.

Run with:
    uvicorn app.main:app --reload --port 8000
"""
import logging
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from app.models import AskRequest, AskResponse
from app.intent import classify_intent
from app.actions import create_ticket, check_ticket_status, fetch_employee
from app.rag import retrieve_context
from app.llm import generate_answer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("enterprise-assistant")

app = FastAPI(
    title="Enterprise AI Assistant",
    description="A minimal AI-powered enterprise assistant: RAG Q&A over "
                 "policy docs + business actions (tickets, employee lookup).",
    version="1.0.0",
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    question = request.question

    try:
        intent, meta = classify_intent(question)
        logger.info(f"question={question!r} intent={intent} meta={meta}")

        if intent == "create_ticket":
            result = create_ticket(question, meta)
            return AskResponse(
                answer=result["message"],
                intent=intent,
                action_taken="create_ticket",
                data=result["ticket"],
                used_llm=False,
            )

        if intent == "check_ticket":
            result = check_ticket_status(meta.get("ticket_id"))
            return AskResponse(
                answer=result["message"],
                intent=intent,
                action_taken="check_ticket_status",
                data=result["ticket"],
                used_llm=False,
            )

        if intent == "fetch_employee":
            result = fetch_employee(meta.get("employee_id"))
            return AskResponse(
                answer=result["message"],
                intent=intent,
                action_taken="fetch_employee",
                data=result["employee"],
                used_llm=False,
            )

        # default: RAG-based Q&A over policy documents
        context, sources = retrieve_context(question)
        answer, used_llm = generate_answer(question, context)
        return AskResponse(
            answer=answer,
            intent="rag_qa",
            action_taken=None,
            data=None,
            sources=sources,
            used_llm=used_llm,
        )

    except Exception as e:
        # Catch-all: never let an unhandled exception surface as a raw 500
        # with a stack trace to the caller. Log it, return a clean message.
        logger.exception("Unhandled error in /ask")
        raise HTTPException(
            status_code=500,
            detail="Something went wrong processing your question. Please try again.",
        ) from e


# Clean 422 responses for validation/guardrail failures (empty question,
# blocked patterns, too long, etc.) instead of FastAPI's default verbose format.
@app.exception_handler(ValidationError)
def validation_exception_handler(request, exc):
    return JSONResponse(status_code=422, content={"detail": str(exc)})
