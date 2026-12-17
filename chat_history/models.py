"""One message of a saved chat."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

ROLES = ("user", "assistant")


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _source(source: dict) -> dict:
    data = {"filename": str(source.get("filename", "")), "page_number": source.get("page_number")}
    if source.get("document_id"):  # which document to open when the chip is clicked
        data["document_id"] = str(source["document_id"])
    return data


@dataclass
class Message:
    role: str                            # "user" | "assistant"
    text: str
    timestamp: str = field(default_factory=now)
    sources: list[dict] | None = None    # assistant only: [{"filename", "page_number", "document_id"?}]
    kind: str | None = None              # "switch": a scope change, shown as a pill, not a bubble
    locked_by: list[str] | None = None   # main chat: the password-protected documents it came from

    def __post_init__(self):
        if self.role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}, not {self.role!r}")

    def to_dict(self) -> dict:
        data = {"role": self.role, "text": self.text, "timestamp": self.timestamp}
        if self.sources:
            data["sources"] = [_source(s) for s in self.sources if isinstance(s, dict)]
        if self.kind:
            data["kind"] = self.kind
        if self.locked_by:
            data["locked_by"] = [str(document_id) for document_id in self.locked_by]
        return data

    @classmethod
    def from_dict(cls, data) -> Message | None:
        """A stored row, or None for one that is damaged (it is skipped, not fatal)."""
        if not isinstance(data, dict) or data.get("role") not in ROLES or not isinstance(data.get("text"), str):
            return None
        sources, locked_by = data.get("sources"), data.get("locked_by")
        return cls(role=data["role"], text=data["text"], timestamp=str(data.get("timestamp") or ""),
                   sources=sources if isinstance(sources, list) else None,
                   kind=data.get("kind") if isinstance(data.get("kind"), str) else None,
                   locked_by=locked_by if isinstance(locked_by, list) else None)
