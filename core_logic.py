"""Core agent logic for the Truth Layer fact-checking app.

This module intentionally contains no Streamlit imports so the pipeline can be
tested from scripts, notebooks, or a future API layer.
"""

from __future__ import annotations

import io
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Callable

import pdfplumber
from dotenv import load_dotenv
from google import genai
from google.genai import types
from tavily import TavilyClient


ProgressCallback = Callable[[str], None]


MAX_TEXT_CHARS = 120_000
DEFAULT_MODEL = "gemini-1.5-flash"


@dataclass
class Claim:
    """A specific factual assertion extracted from a document."""

    claim: str
    category: str = "Uncategorized"
    source_context: str = ""
    why_check: str = ""


class FactCheckAgent:
    """Extracts claims from PDFs, searches for evidence, and reconciles facts."""

    def __init__(
        self,
        gemini_api_key: str | None = None,
        tavily_api_key: str | None = None,
        model_name: str = DEFAULT_MODEL,
        max_claims: int = 15,
        search_results: int = 5,
        search_depth: str = "advanced",
    ) -> None:
        load_dotenv()

        self.gemini_api_key = gemini_api_key or os.getenv("GEMINI_API_KEY")
        self.tavily_api_key = tavily_api_key or os.getenv("TAVILY_API_KEY")
        self.model_name = model_name
        self.max_claims = max_claims
        self.search_results = search_results
        self.search_depth = search_depth

        if not self.gemini_api_key:
            raise ValueError("Missing Gemini API key.")
        if not self.tavily_api_key:
            raise ValueError("Missing Tavily API key.")

        self.gemini_client = genai.Client(api_key=self.gemini_api_key)
        self.tavily_client = TavilyClient(api_key=self.tavily_api_key)

    def run(
        self,
        pdf_bytes: bytes,
        progress_callback: ProgressCallback | None = None,
    ) -> list[dict[str, Any]]:
        """Run the full extract-search-reconcile pipeline for a PDF."""

        progress = progress_callback or (lambda _message: None)

        progress("Reading PDF text...")
        document_text = extract_text_from_pdf(pdf_bytes)
        if len(document_text) > MAX_TEXT_CHARS:
            progress(
                f"PDF text is long, using the first {MAX_TEXT_CHARS:,} characters for claim extraction."
            )
            document_text = document_text[:MAX_TEXT_CHARS]

        progress("Extracting atomic claims...")
        claims = self.extract_claims(document_text)
        claims = claims[: self.max_claims]

        if not claims:
            progress("No checkable statistics, dates, figures, or specifications were found.")
            return []

        results: list[dict[str, Any]] = []
        for index, claim in enumerate(claims, start=1):
            progress(f"Searching evidence for claim {index}/{len(claims)}...")
            search_payload = self.search_claim(claim.claim)

            progress(f"Reconciling claim {index}/{len(claims)} with current sources...")
            verification = self.reconcile_claim(claim, search_payload)
            verification["claim"] = claim.claim
            verification["category"] = claim.category
            verification["source_context"] = claim.source_context
            verification["search_query"] = search_payload.get("query", "")
            verification["sources"] = search_payload.get("sources", [])
            results.append(verification)

        progress("Fact-check complete.")
        return results

    def extract_claims(self, document_text: str) -> list[Claim]:
        """Use Gemini to extract atomic, checkable claims from raw document text."""

        system_prompt = """
You are a claim extraction engine for a fact-checking agent.

Extract only atomic claims that can be verified against external sources. An
atomic claim is a single specific statistic, financial figure, date, technical
specification, market share number, growth rate, headcount, valuation, revenue,
scientific measurement, regulation date, launch date, or similar concrete fact.

Ignore vague opinions, marketing language, and generic claims that cannot be
searched. Split bundled statements into separate atomic claims.

Return only valid JSON. The top-level value must be a JSON array. Each item must
use this exact shape:
{
  "claim": "one precise checkable claim",
  "category": "Statistic | Financial | Date | Technical | Market | Other",
  "source_context": "short quote or context from the document",
  "why_check": "why this claim needs verification"
}
"""

        response = self.gemini_client.models.generate_content(
            model=self.model_name,
            contents=f"PDF text:\n\n{document_text}",
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )

        raw_claims = _parse_json(response.text)
        if isinstance(raw_claims, dict):
            raw_claims = raw_claims.get("claims", [])
        if not isinstance(raw_claims, list):
            raise ValueError("Claim extraction did not return a JSON list.")

        claims: list[Claim] = []
        for item in raw_claims:
            if isinstance(item, str):
                claim_text = item.strip()
                if claim_text:
                    claims.append(Claim(claim=claim_text))
                continue

            if not isinstance(item, dict):
                continue

            claim_text = str(item.get("claim", "")).strip()
            if not claim_text:
                continue

            claims.append(
                Claim(
                    claim=claim_text,
                    category=str(item.get("category", "Other")).strip() or "Other",
                    source_context=str(item.get("source_context", "")).strip(),
                    why_check=str(item.get("why_check", "")).strip(),
                )
            )

        return claims

    def search_claim(self, claim: str) -> dict[str, Any]:
        """Search Tavily for recent, reputable evidence about a claim."""

        query = (
            f"{claim} latest current data 2024 2025 2026 official source factual verification"
        )
        response = self.tavily_client.search(
            query=query,
            search_depth=self.search_depth,
            max_results=self.search_results,
            include_answer=True,
            include_raw_content=False,
        )

        sources = []
        for result in response.get("results", []):
            sources.append(
                {
                    "title": result.get("title", "Untitled source"),
                    "url": result.get("url", ""),
                    "content": result.get("content", ""),
                    "score": result.get("score"),
                }
            )

        return {
            "query": query,
            "answer": response.get("answer", ""),
            "sources": sources,
        }

    def reconcile_claim(self, claim: Claim, search_payload: dict[str, Any]) -> dict[str, Any]:
        """Use Gemini to compare a claim with live search evidence."""

        system_prompt = """
You are a skeptical fact-checker for a "Truth Layer" verification system.

Your job is to compare a document claim against live search evidence. Prefer
official, primary, and reputable sources. Look specifically for the most recent
available data, especially 2024-2025 data or newer when available. Be wary of
stale numbers that were true years ago but are no longer current.

Trap awareness:
- Some PDFs intentionally contain hallucinated or impossible statistics.
- Treat huge claims like "$900 trillion revenue", impossible market sizes, or
  suspiciously precise numbers with extra skepticism.
- If search results do not support a claim, do not give it the benefit of the
  doubt.

Classify the claim into exactly one status:
- "Verified": The claim matches current reputable evidence.
- "Inaccurate": The claim is outdated, incomplete, or slightly wrong. Provide
  the current real fact.
- "False": No evidence supports the claim, or evidence directly contradicts it.

Return only valid JSON using this exact shape:
{
  "status": "Verified | Inaccurate | False",
  "real_fact": "the corrected/current fact, or a concise confirmation",
  "explanation": "brief reasoning grounded in the supplied search evidence",
  "confidence": 0.0,
  "source_urls": ["https://..."]
}
"""

        evidence = {
            "claim": claim.claim,
            "claim_category": claim.category,
            "document_context": claim.source_context,
            "tavily_answer": search_payload.get("answer", ""),
            "sources": search_payload.get("sources", []),
        }

        response = self.gemini_client.models.generate_content(
            model=self.model_name,
            contents=json.dumps(evidence, ensure_ascii=False),
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )

        parsed = _parse_json(response.text)
        if not isinstance(parsed, dict):
            raise ValueError("Verification did not return a JSON object.")

        parsed["status"] = _normalize_status(parsed.get("status"))
        parsed["confidence"] = _normalize_confidence(parsed.get("confidence"))
        parsed.setdefault("real_fact", "")
        parsed.setdefault("explanation", "")
        parsed.setdefault("source_urls", [])

        if not parsed["source_urls"]:
            parsed["source_urls"] = [
                source["url"]
                for source in search_payload.get("sources", [])
                if source.get("url")
            ][:3]

        return parsed


def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """Extract plain text from a PDF byte stream."""

    if not pdf_bytes:
        raise ValueError("The uploaded PDF is empty.")

    pages: list[str] = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for index, page in enumerate(pdf.pages, start=1):
            page_text = page.extract_text() or ""
            if page_text.strip():
                pages.append(f"--- Page {index} ---\n{page_text.strip()}")

    text = "\n\n".join(pages).strip()
    if not text:
        raise ValueError(
            "No selectable text was found in this PDF. Try a text-based PDF rather than a scanned image."
        )
    return text


def _parse_json(raw_text: str | None) -> Any:
    """Parse JSON from model output, including fenced fallbacks."""

    if not raw_text:
        raise ValueError("The model returned an empty response.")

    text = raw_text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    fenced_match = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL)
    if fenced_match:
        fenced_text = fenced_match.group(1).strip()
        try:
            return json.loads(fenced_text)
        except json.JSONDecodeError:
            pass

    first_array = text.find("[")
    last_array = text.rfind("]")
    if first_array != -1 and last_array != -1 and last_array > first_array:
        return json.loads(text[first_array : last_array + 1])

    first_object = text.find("{")
    last_object = text.rfind("}")
    if first_object != -1 and last_object != -1 and last_object > first_object:
        return json.loads(text[first_object : last_object + 1])

    raise ValueError("Could not parse JSON from the model response.")


def _normalize_status(status: Any) -> str:
    value = str(status or "").strip().lower()
    if "verified" in value:
        return "Verified"
    if "inaccurate" in value or "outdated" in value or "partial" in value:
        return "Inaccurate"
    return "False"


def _normalize_confidence(confidence: Any) -> float:
    try:
        value = float(confidence)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, value))
