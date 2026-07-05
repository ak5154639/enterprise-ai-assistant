"""
Simple test client - run this while the server is up to exercise both
required test cases (and a couple of bonus ones) for the demo video.

Usage:
    uvicorn app.main:app --reload --port 8000   # in one terminal
    python test_client.py                       # in another
"""
import json
import httpx

BASE_URL = "http://localhost:8000"


def call(question: str):
    print(f"\n>>> QUESTION: {question}")
    try:
        r = httpx.post(f"{BASE_URL}/ask", json={"question": question}, timeout=30)
        print(f"HTTP {r.status_code}")
        print(json.dumps(r.json(), indent=2))
    except Exception as e:
        print(f"Request failed: {e}")


if __name__ == "__main__":
    print("=" * 70)
    print("TEST 1 (required): Normal business query -> RAG over policy docs")
    print("=" * 70)
    call("How many casual leave days am I entitled to per year?")

    print("\n" + "=" * 70)
    print("TEST 2 (required): Challenging query -> ambiguous action, missing info")
    print("=" * 70)
    call("My laptop screen is broken, please help urgently")

    print("\n" + "=" * 70)
    print("BONUS: Business action - employee lookup")
    print("=" * 70)
    call("What is the leave balance of employee E1002?")

    print("\n" + "=" * 70)
    print("BONUS: Invalid input -> guardrail rejection (empty question)")
    print("=" * 70)
    call("")
