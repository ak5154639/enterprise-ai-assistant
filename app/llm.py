"""
LLM wrapper.

Calls the Anthropic Claude API to turn retrieved context into a natural-language
answer. If no API key is configured, or the API call fails for any reason
(network issue, rate limit, bad key), we DO NOT crash the request - we fall
back to a deterministic extractive answer built directly from the retrieved
context. This is the "error handling and fallback logic" piece: the assistant
always returns a useful answer, it just degrades gracefully in quality when
the LLM is unavailable, and it's transparent about which path was used via the
`used_llm` flag in the response.
"""
import os
import logging

logger = logging.getLogger("llm")

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")
MODEL = "claude-sonnet-4-6"

_client = None
if ANTHROPIC_API_KEY:
    try:
        import anthropic
        _client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    except Exception as e:  # SDK not installed, bad key format, etc.
        logger.warning(f"Could not initialize Anthropic client: {e}")
        _client = None


def _extractive_fallback(question: str, context: str) -> str:
    """No-LLM fallback: return the retrieved context directly, framed as an answer."""
    if not context:
        return (
            "I couldn't find anything relevant to that question in the company "
            "knowledge base. Could you rephrase it, or let me know if this should "
            "be raised as a support ticket instead?"
        )
    return (
        "Based on company policy documents (LLM unavailable, showing retrieved "
        f"policy text directly):\n\n{context}"
    )


def generate_answer(question: str, context: str) -> tuple[str, bool]:
    """
    Returns (answer_text, used_llm_bool).
    """
    if not context:
        return _extractive_fallback(question, context), False

    if _client is None:
        return _extractive_fallback(question, context), False

    prompt = (
        "You are an internal enterprise assistant. Answer the employee's question "
        "using ONLY the policy context below. Be concise (2-4 sentences). If the "
        "context doesn't fully answer the question, say what is known and suggest "
        "raising a support ticket for the rest.\n\n"
        f"Policy context:\n{context}\n\n"
        f"Employee question: {question}"
    )

    try:
        response = _client.messages.create(
            model=MODEL,
            max_tokens=300,
            messages=[{"role": "user", "content": prompt}],
        )
        text_blocks = [b.text for b in response.content if b.type == "text"]
        answer = "\n".join(text_blocks).strip()
        if not answer:
            raise ValueError("empty response from model")
        return answer, True
    except Exception as e:
        logger.warning(f"LLM call failed, falling back to extractive answer: {e}")
        return _extractive_fallback(question, context), False
