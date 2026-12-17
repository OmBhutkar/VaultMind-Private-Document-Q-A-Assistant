# Document Alerts & Action Tracking

Finds the dates in your documents that need action — an expiry, a due date, a
renewal, a deadline, an appointment, an event — and lists them on the **Alerts
page**, most urgent first. The dashboard does not list them: it has only an
**Alerts button** (beside *Manage My Documents*, with the number of open alerts)
and the bell in the app bar, both of which open that page.
Mark an alert as **read** when it is done and it moves to **Completed events**.

```
extracted date -> action type -> date calculation -> severity -> alert -> dashboard
```

## It never invents anything

An alert exists only when **a valid date is written in a document next to words
that say what it is for**. No language model is involved and nothing is derived.

| Document says | Result |
|---|---|
| `Expiry Date: 02-Oct-2026` | alert |
| `Insurance Premium: Rs. 15,000` | nothing — an amount is not a date |
| `Policy valid for one year` | nothing — no expiry date is written, none is calculated |
| `Document Created: 01-Jan-2026` | nothing — not an action |
| `Due Date: soon` / `Expiry Date: 31-Feb-2026` | nothing — not a real date |
| `Policy Period: 10-Feb-2026` | nothing — one date of a period is its start |
| `Policy Period: 10-Feb-2026 to 09-Feb-2027` | alert for 09-Feb-2027 (the written end) |
| bank statement rows (`Date / Description / Debit`) | nothing — no event column |

## How a document is read

`modules/text_processing.parse_fields()` (the same reader `extractive.py` uses)
turns each line of the stored, cleaned text into `{label, value, row, header}`.
Three shapes are understood (`action_detector.py`):

* **field** — `Expiry Date: 09-Feb-2027`: the *label* says what the date is.
* **schedule** — a table whose rows start with a date and which has a column
  naming the event (`Match`, `Milestone`, `Event`, `Exam`, ...):
  `10-Mar-2027 — Time: 09:00 AM; Match: A vs B` becomes an event, with the time.
* **prose** — `... valid until 31-Dec-2026`: an action keyword followed, after at
  most a few filler words, by a date.

Dates (`date_parser.py`): `01-Oct-2026`, `1 October 2026`, `October 1, 2026`,
`01/10/2026`, `01-10-2026`, `01.10.2026`, `2026-10-01`, digits of any script.
Day first — change `DATE_ORDER` in `alert_rules.py` for month first. Refused:
month without a day, two-digit years, impossible dates, and dates glued into an
identifier (`MSI/MOT/2026/12/05`).

## Messages and severity

| Action | today | tomorrow | later | past |
|---|---|---|---|---|
| expiry / warranty expiry | Expires today | Expires tomorrow | Expires in X days | Expired X days ago |
| payment due | Payment due today | Payment due tomorrow | Payment due in X days | Payment overdue by X days |
| renewal | Renews today | Renews tomorrow | Renews in X days | Renewal was X days ago |
| deadline | Deadline is today | Deadline is tomorrow | Deadline in X days | Deadline passed X days ago |
| appointment | Appointment today | Appointment tomorrow | Appointment in X days | *(not shown)* |
| event | Event today | Event tomorrow | Event in X days | *(not shown)* |
| service due, due | Service due today / Due today | … | … | Service overdue / Overdue by X days |

Never "-3 days"; "1 day", "2 days".

| Severity | When |
|---|---|
| critical | due today or tomorrow, already past |
| warning | 2–7 days |
| upcoming | 8–30 days |
| normal | more than 30 days |

Sorted critical → normal, nearest date first within each.

What is shown (`alert_rules.py`): an expired or overdue item for 90 days
(`PAST_DISPLAY_DAYS`); nothing further than 365 days ahead (`MAX_FUTURE_DAYS`);
events only within 30 days (`EVENT_HORIZON_DAYS`); a past appointment or event
is not shown at all (nothing left to do).

## Design decisions

* **Derived, not stored.** Alerts are computed from the documents already on
  disk each time (cached until a document, a lock, or the date changes), not
  kept in a table. So a deleted, re-categorised or re-uploaded document can
  never leave a stale alert behind, and processing a document twice cannot
  duplicate one. An alert's `id` is `sha1(document + action + date + subject)`.
* **A newer upload replaces the older one.** Of several documents with the same
  file name (`Health Insurance.pdf`, `Health Insurance (1).pdf`), only the newest
  contributes — so uploading the renewed policy replaces the old expiry. Keyed on
  the file name; a document you want kept separate needs a different name.
* **Locked documents never show their content**, exactly as chat skips them
  (`retrieval.locked_document_ids`): the dashboard, the bell and `/api/alerts`
  leave a password-protected document's alerts out until it is unlocked. The
  Alerts page lists such a document by **name and counts only** ("1 alert · 2
  completed") with a password box; no date, title or message of what is inside.
  The newest-upload rule is applied before the lock check, so a locked renewal
  still replaces the old file's expiry.
* **Marked-as-read is remembered, not derived.** `completion_store.py` keeps the
  ids (and a copy of the alert) in `data/users/<user>/documents/alerts_completed.json`.
  An alert's id contains its date, so a renewed document (new date) raises a new
  alert on its own. A deleted document's completed events disappear with it, and
  those of a locked document are hidden like its open alerts.
* **Per user.** The user always comes from the session (`modules/security`).

## The Alerts page (`/alerts`)

| Part | Behaviour |
|---|---|
| Alerts tab | open alerts, each with **Mark as read** |
| Completed events tab | what was marked as read and when; **Move back** returns it (not offered once the document no longer produces that alert, e.g. an event whose day has passed) |
| Private documents | one row per locked document that has alerts: enter its 4-digit password to see them (same check and 5-attempt lockout as opening the document) |

Every action (`POST /api/alerts/<id>/complete`, `/reopen`) answers with the page
body and the bell freshly rendered (`_alerts_panel.html`, `_alert_bell.html`) and
`alerts.js` swaps them in, so the browser never works out a list for itself.
Unlocking does **not** reload the page: the server relocks every document when an
ordinary page is opened (`app.py`), so `alerts.js` unlocks through
`/shared/<id>/unlock` and then asks `/api/alerts/panel`. Leaving the page, or
reloading it, locks the documents again.

## Extending it (only `alert_rules.py`)

* A new label word: add it to the right pattern in `LABEL_RULES`
  (`"Vaccination due"` -> one regex alternative).
* A new action type: add an `ActionSpec` to `ACTIONS` (its five messages) and a
  `_rule(...)` for it in `LABEL_RULES`. Nothing else changes.
* A document type that refines an action: `DOC_TYPE_ACTIONS`.
* A new schedule column: `EVENT_ROW_HEADERS`. Thresholds and windows: the
  constants at the top.

## Pieces

| File | Job |
|---|---|
| `alert_rules.py` | every word list, message, threshold |
| `date_parser.py` | explicit dates -> real dates |
| `action_detector.py` | document text -> dated actions |
| `alert_formatter.py` | days remaining -> message, severity, id |
| `alert_service.py` | a user's documents -> sorted alerts (+ summary); complete / reopen; completed and locked-document lists |
| `completion_store.py` | the alerts marked as read, per user |
| `alert_routes.py` | blueprint: `/alerts`, `/api/alerts`, `/count`, `/completed`, `/panel`, `/<id>`, `/<id>/complete`, `/<id>/reopen`, the bell |
| `models.py` | `Alert`, `Candidate` |

UI: the Alerts button in `templates/dashboard.html`, the bell in
`templates/_alert_bell.html` (included by `_nav.html`), the page in
`templates/alerts.html` + `_alerts_panel.html`, styles in `static/css/pages.css` /
`style.css`, behaviour in `static/js/alerts.js` (the page) and
`static/js/dashboard.js` (refreshes after an upload; a toast when something is
critical).

## Known limits

Month names are English only (numeric dates work in any script). Hindi/Marathi
*labels* are recognised for the common words (`समाप्ति तिथि`, `अंतिम तारीख`,
`देय तारीख`, ...); others need adding to `alert_rules.py`. Event detection needs
a schedule table with an event column; an event only mentioned in a sentence is
not an alert.

Tests: `tests/test_alerts.py`, `tests/test_alerts_page.py` (the page, mark as
read, locked documents, and the password needed to delete a Private document).
