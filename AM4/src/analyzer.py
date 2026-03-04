from __future__ import annotations

from .llm_client import GeminiClient
from .models import AnalyzeResponse, Complaint
from .prefilter import prefilter


def analyze_reviews(reviews: list[str]) -> AnalyzeResponse:
    """
    Analyze a list of review strings using Gemini API (FREE).
    Supports Banglish, Bengali, and English reviews.
    
    Args:
        reviews: List of review text strings
    
    Returns:
        AnalyzeResponse with complaints extracted
    """
    total = len(reviews)
    kept_texts: list[str] = []
    ignored = 0
    reasons: dict[str, int] = {}

    # Step 1: Pre-filter reviews (skip too short ones)
    for text in reviews:
        decision = prefilter(text)
        if not decision.keep:
            ignored += 1
            reasons[decision.reason or "unknown"] = reasons.get(decision.reason or "unknown", 0) + 1
            continue
        kept_texts.append(text.strip())

    # Step 2: Extract complaints using Gemini API (FREE)
    complaints: list[Complaint] = []
    if kept_texts:
        llm = GeminiClient()
        complaints = llm.extract_complaints(kept_texts)

    return AnalyzeResponse(
        total_reviews=total,
        kept_reviews=len(kept_texts),
        ignored_reviews=ignored,
        complaints=complaints,
        debug={"prefilter_reasons": reasons},
    )
