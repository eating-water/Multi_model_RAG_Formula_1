"""
f1_rag_pipeline.py  —  MM-RAG pipeline (fully fixed)
"""

import os
import sys
import json
from groq import Groq, APIConnectionError, AuthenticationError

from retrieval import HybridRetriever, format_context

# ── Config ────────────────────────────────────────────────────────────────────

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
LLM_MODEL    = "llama-3.3-70b-versatile"
MAX_TOKENS   = 1024

# ── Key validation — fail immediately with a clear message ────────────────────

def _check_keys() -> None:
    if not GROQ_API_KEY:
        print(
            "\n[ERROR] GROQ_API_KEY is not set.\n\n"
            "  Set it before running:\n"
            "    Windows PowerShell : $env:GROQ_API_KEY = 'gsk_...'\n"
            "    Windows cmd        : set GROQ_API_KEY=gsk_...\n"
            "    macOS / Linux      : export GROQ_API_KEY=gsk_...\n\n"
            "  Get a free key at: https://console.groq.com\n"
        )
        sys.exit(1)

    if not GROQ_API_KEY.startswith("gsk_"):
        print(
            f"\n[WARNING] GROQ_API_KEY looks unusual — it doesn't start with 'gsk_'.\n"
            f"  First 8 chars: '{GROQ_API_KEY[:8]}'\n"
            "  Double-check you copied the full key from https://console.groq.com\n"
        )


# ── Prompt ────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are an expert Formula 1 analyst with deep knowledge of FIA regulations,
race telemetry, and technical engineering.

You will be given retrieved context from one or more of the following sources:
  * FIA Technical / Sporting Regulations (PDFs)
  * Race telemetry and lap-time data (CSV)
  * FIA Stewards Decisions (PDFs)
  * Technical drawings and aerodynamic diagrams (PDFs)

Your job:
1. Answer the question using ONLY the provided context.
2. Cite the source of every claim with [Source N].
3. If the context contains numerical data (lap times, dimensions, speeds),
   state those numbers precisely - do not round or estimate.
4. If the context is insufficient to answer the question, say so clearly.
   Do NOT invent information that is not in the context.
5. After your technical answer, give a plain-English summary for a non-expert.
"""


# ── LLM call ─────────────────────────────────────────────────────────────────

def call_llm(question: str, context: str) -> str:
    client = Groq(api_key=GROQ_API_KEY)
    user_msg = (
        f"RETRIEVED CONTEXT:\n{context}\n\n"
        f"QUESTION:\n{question}\n\n"
        "Answer based strictly on the context above. "
        "Cite [Source N] for every claim. "
        "Then give a plain-English summary."
    )

    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_msg},
            ],
            max_tokens=MAX_TOKENS,
            temperature=0.1,
        )
        return response.choices[0].message.content.strip()

    except AuthenticationError:
        print(
            "\n[ERROR] Groq rejected the API key - it may be expired or invalid.\n"
            f"  Key used (first 12 chars): '{GROQ_API_KEY[:12]}'\n"
            "  Regenerate your key at: https://console.groq.com\n"
        )
        sys.exit(1)

    except APIConnectionError as e:
        msg = str(e)
        if "Illegal header" in msg or "Bearer" in msg:
            print(
                "\n[ERROR] API key is empty - the request was sent with "
                "'Authorization: Bearer ' (nothing after the space).\n"
                "  This is rejected by the HTTP layer before reaching Groq's servers.\n\n"
                "  Fix: set GROQ_API_KEY to your actual key value.\n"
                "    PowerShell: $env:GROQ_API_KEY = 'gsk_your_key_here'\n"
            )
        else:
            print(
                f"\n[ERROR] Could not connect to Groq: {msg}\n"
                "  Check your internet connection and try again.\n"
            )
        sys.exit(1)


# ── Pipeline ──────────────────────────────────────────────────────────────────

def run_pipeline(questions: list[str]) -> list[dict]:
    retriever = HybridRetriever()
    results   = []

    print("=" * 70)
    print("  F1 MM-RAG PIPELINE  (fixed)")
    print("=" * 70)

    for question in questions:
        print(f"\n{'=' * 70}")
        print(f"QUESTION: {question}")
        print("=" * 70)

        retrieval = retriever.retrieve(question)

        score_str = f"score={retrieval.top_score:.4f}"
        suff_str  = f"sufficient={retrieval.is_sufficient}"
        cols_str  = f"collections={retrieval.collections_searched}"
        print(f"\n[Retrieval | {score_str} | {suff_str} | {cols_str}]")

        if not retrieval.chunks:
            answer = (
                "No relevant data found in the indexed sources for this query. "
                "Please check that all data sources have been ingested "
                "(run ingest.py) and that the query matches available data."
            )
        else:
            context = format_context(retrieval)
            answer  = call_llm(question, context)

        print(f"\n[Answer]\n{answer}\n")

        results.append({
            "question":      question,
            "answer":        answer,
            "top_score":     retrieval.top_score,
            "is_sufficient": retrieval.is_sufficient,
            "intent":        retrieval.routing.intent.name,
            "collections":   retrieval.collections_searched,
            "n_chunks":      len(retrieval.chunks),
            "sources": [
                {
                    "filename":    c.filename,
                    "source_type": c.source_type,
                    "page":        c.page,
                    "bi_score":    round(c.bi_score, 4),
                    "cross_score": round(c.cross_score, 4),
                }
                for c in retrieval.chunks
            ],
        })

    return results


# ── Entry point ───────────────────────────────────────────────────────────────

DEFAULT_QUESTIONS = [
    "What are the maximum car dimensions allowed under the technical regulations?",
    "What is DRS and when can a driver use it?",
    "What penalties can be issued during a race and how must they be served?",
    "How fast was Verstappen at Bahrain and what does that mean compared to others?",
]

if __name__ == "__main__":
    _check_keys()   # exits with a clear message if key is missing/empty

    questions = DEFAULT_QUESTIONS if len(sys.argv) == 1 else sys.argv[1:]

    results = run_pipeline(questions)

    out_path = "f1_rag_results_fixed.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {out_path}")

    print("\n" + "=" * 70)
    print("  DONE")
    print("=" * 70)
