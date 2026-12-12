"""Turn ranked items into an edition: a JSON payload and a Markdown newsletter.

Editorial rule: items flagged needs_review are NOT printed in the newsletter.
They stay in the JSON under "review_queue" so an editor can check them.
"""
from __future__ import annotations

from datetime import datetime

from news_digest.schemas import DigestItem, Section

SECTION_TITLES = {
    Section.FUNDRAISING: "Fundraising",
    Section.TALENT: "Talent & Leadership Moves",
    Section.HIRING: "Startups Hiring",
    Section.SPOTLIGHT: "Company Spotlight",
}
LABELS = {
    "company": "Company", "round": "Round", "amount": "Amount", "investors": "Investors",
    "person": "Person", "previous_role": "Previous role", "new_role": "New role",
    "stage": "Stage", "notable_roles": "Notable roles", "apply_or_source_url": "Apply / source",
    "what_they_do": "What they do", "why_it_matters": "Why it matters",
}


def build_edition(items: list[DigestItem], stats: dict, now: datetime) -> dict:
    """Group items by section, keeping the ranking order inside each section."""
    published = [i for i in items if not i.needs_review]
    sections = []
    for section, title in SECTION_TITLES.items():
        group = [i.model_dump(mode="json") for i in published if i.section == section]
        sections.append({"id": section.value, "title": title, "items": group})
    return {
        "generated_at": now.isoformat(),
        "title": f"Startup Digest, {now:%d %B %Y}",
        "sections": sections,
        "review_queue": [i.model_dump(mode="json") for i in items if i.needs_review],
        "run_stats": stats,
    }


def _escape(text: str) -> str:
    """Headlines come from the web: stop them from breaking the Markdown."""
    text = " ".join(str(text).split())  # no newlines inside a heading or bullet
    for char in "\\`*_[]<>#":
        text = text.replace(char, "\\" + char)
    return text


def _link(url: str) -> str:
    return f"<{url.replace('<', '%3C').replace('>', '%3E').replace(' ', '%20')}>"


def _item_markdown(item: dict) -> list[str]:
    fields = item["fields"]
    lines = [f"### {_escape(item['headline'])}", ""]
    if fields.get("summary"):
        lines += [_escape(fields["summary"]), ""]
    for name, value in fields.items():
        if name == "summary" or not value:  # missing facts are left out, not "N/A"
            continue
        if name == "apply_or_source_url":
            value = _link(value)
        else:
            value = _escape(", ".join(value) if isinstance(value, list) else value)
        lines.append(f"- **{LABELS[name]}:** {value}")
    lines.append(f"- **Sources:** {' '.join(_link(u) for u in item['source_urls'])}")
    return lines + [""]


def to_markdown(edition: dict) -> str:
    lines = [f"# {edition['title']}", ""]
    for section in edition["sections"]:
        if not section["items"]:  # do not print empty headings
            continue
        lines += [f"## {section['title']}", ""]
        for item in section["items"]:
            lines += _item_markdown(item)
    if not any(s["items"] for s in edition["sections"]):
        lines += ["No verified stories in this edition.", ""]
    return "\n".join(lines)
