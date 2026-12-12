"""Day 2 data models: what we ask the LLM for, and what we publish.

Two separate models on purpose:
  - Extraction: the raw LLM answer. Never trusted as-is.
  - DigestItem: what survives validation. URLs and dates are attached by OUR code,
    so the model cannot invent a link.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class Section(str, Enum):
    FUNDRAISING = "fundraising"
    TALENT = "talent_moves"
    HIRING = "startups_hiring"
    SPOTLIGHT = "company_spotlight"
    IRRELEVANT = "irrelevant"  # lets the model say "drop this" instead of forcing a fit


# Which extracted fields belong to each section (from the task spec).
SECTION_FIELDS: dict[Section, tuple[str, ...]] = {
    Section.FUNDRAISING: ("company", "round", "amount", "investors", "summary"),
    Section.TALENT: ("person", "previous_role", "new_role", "summary"),
    Section.HIRING: ("company", "stage", "notable_roles", "apply_or_source_url"),
    Section.SPOTLIGHT: ("company", "what_they_do", "why_it_matters"),
}

# Without these an item is not publishable as-is, so it gets flagged for review.
REQUIRED_FIELDS: dict[Section, tuple[str, ...]] = {
    Section.FUNDRAISING: ("company", "summary"),
    Section.TALENT: ("person", "new_role", "summary"),
    Section.HIRING: ("company", "notable_roles"),
    Section.SPOTLIGHT: ("company", "what_they_do", "why_it_matters"),
}


class Extraction(BaseModel):
    """One FLAT schema for all sections.

    Why flat instead of four separate schemas: it needs one LLM call per story
    (classify + extract together), and strict structured output on most APIs does
    not accept a union at the top level. Unused fields are simply null.
    """

    model_config = ConfigDict(extra="forbid")

    section: Section
    confidence: float = Field(ge=0, le=1)
    company: Optional[str] = None
    round: Optional[str] = None
    amount: Optional[str] = None
    investors: Optional[list[str]] = None
    person: Optional[str] = None
    previous_role: Optional[str] = None
    new_role: Optional[str] = None
    stage: Optional[str] = None
    notable_roles: Optional[list[str]] = None
    apply_or_source_url: Optional[str] = None
    what_they_do: Optional[str] = None
    why_it_matters: Optional[str] = None
    summary: Optional[str] = None


class DigestItem(BaseModel):
    cluster_id: str
    section: Section
    headline: str
    fields: dict  # only the fields of this section
    source_urls: list[str]
    published_at: Optional[datetime] = None
    confidence: float
    needs_review: bool = False
    review_reasons: list[str] = Field(default_factory=list)
    score: float = 0.0


class LLMStats(BaseModel):
    llm_calls: int = 0
    llm_failures: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    clusters_skipped_over_limit: int = 0
    irrelevant_dropped: int = 0
    items_published: int = 0
    items_needing_review: int = 0
