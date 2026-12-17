"""Plain data structures for the alerts feature."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date


@dataclass(frozen=True)
class Candidate:
    """A dated action found in a document, before any date arithmetic."""
    action_type: str
    date: date
    source_field: str      # the label (or table row) the date was read from
    subject: str = ""      # what it is about, when the label says more than the action ("PUC")
    detail: str = ""       # extra text worth showing next to it (an event's time)
    page: int = 1
    context: str = ""      # a date found in a sentence: that sentence, as the document writes it


@dataclass(frozen=True)
class Alert:
    id: str                # stable: document + action + date + subject
    document_id: str
    document_name: str
    document_type: str     # the document's category
    action_type: str
    action_label: str      # "Expiry", "Due date": names the date when it is displayed
    title: str             # the document's display name
    date: str              # YYYY-MM-DD
    date_display: str      # 02-Oct-2026
    days_remaining: int    # negative once the date has passed
    severity: str          # critical | warning | upcoming | normal
    message: str           # "Expires tomorrow"
    source_field: str
    subject: str = ""
    detail: str = ""
    page: int = 1
    # Alerts are derived on demand, not stored: created_at is when the
    # document entered the vault, updated_at when this alert was computed.
    created_at: str = ""
    updated_at: str = ""
    context: str = ""      # the document's sentence around the date, when it came from one
    custom: bool = False   # the user's own reminder (alerts/custom_reminders.py), not read from the document

    def to_dict(self) -> dict:
        return asdict(self)
