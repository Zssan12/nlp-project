"""Answer generation variants for M0 (no-memory), M1/M3 (standard), M2 (long-chain), and M4/M5 (CoSMo short-chain)."""

from __future__ import annotations

import json
import re

ANSWER_NO_MEMORY = """Answer the question concisely based only on general knowledge and the question itself (no external memory context is provided).

Question: {question}

Return JSON: {{"reasoning": "brief thought", "answer": "concise answer"}}
Return ONLY JSON."""

ANSWER_STANDARD = """Answer the question based on the provided context.

Question: {question}

Context:
{context}

Rules:
1. Answer in 1-10 words when possible. Shorter and more specific is ALWAYS better.
2. Use EXACT words from context. Be SPECIFIC, not vague.
3. For inference questions ("Would X likely..."), answer "Likely yes/no" with brief reason.

Return JSON: {{"reasoning": "brief thought", "answer": "concise answer"}}
Return ONLY JSON."""

ANSWER_LONG_CHAIN = """Think step by step across ALL provided memory items, trace every candidate entity and intermediate step explicitly before concluding.

Question: {question}

Context:
{context}

Return JSON: {{"reasoning": "detailed multi-step chain", "answer": "concise answer"}}
Return ONLY JSON."""

ANSWER_SHORT_CHAIN = """Answer using the structured compact evidence segments below. Keep reasoning focused strictly on the verified segments and output a concise answer (1-10 words).

Question: {question}

Compact Evidence Segments:
{context}

Return JSON: {{"reasoning": "compact segment alignment", "answer": "concise answer"}}
Return ONLY JSON."""


def clean_answer(ans: str) -> str:
    for prefix in (
        "the answer is ",
        "based on the context, ",
        "according to the context, ",
        "the answer would be ",
    ):
        if ans.lower().startswith(prefix):
            ans = ans[len(prefix) :]
    return ans.strip(" *_`\"'")


def parse_answer(response: str) -> str:
    if not response:
        return "unknown"
    try:
        m = re.search(r"\{[^{}]*\}", response, re.DOTALL)
        if m:
            obj = json.loads(m.group())
            ans = str(obj.get("answer", "")).strip().strip("\"'")
            if ans and ans.lower() not in (
                "i don't know",
                "not mentioned",
                "not specified",
                "unknown",
                "n/a",
            ):
                return clean_answer(ans)
    except (json.JSONDecodeError, AttributeError):
        pass
    m = re.search(r'"answer"\s*:\s*"([^"]*)"', response)
    if m:
        return clean_answer(m.group(1))
    return response.split("\n")[0].strip()[:60] if response else "unknown"


def generate_answer(llm_call, question: str, context: str, mode: str = "standard") -> str:
    templates = {
        "no_memory": ANSWER_NO_MEMORY,
        "standard": ANSWER_STANDARD,
        "long_chain": ANSWER_LONG_CHAIN,
        "short_chain": ANSWER_SHORT_CHAIN,
    }
    tmpl = templates.get(mode, ANSWER_STANDARD)
    prompt = tmpl.format(question=question, context=context)
    # 来源：baseline_locomo/memsys/answering.py:71（沿用 max_tokens=512, temperature=0.0）
    max_toks = 512
    msgs = [
        {"role": "system", "content": "Professional Q&A assistant. Concise answers. JSON output only."},
        {"role": "user", "content": prompt},
    ]
    return parse_answer(llm_call(msgs, max_toks, 0.0))
