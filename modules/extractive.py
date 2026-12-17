"""
Deterministic answers straight from structured fields — no generation, so
nothing can be invented.

direct_answer()   The fast path. Used only when the question explicitly
                  names a field ("What is my policy number?" names "Policy
                  Number") and every other specific word in it is accounted
                  for. The value is returned verbatim, in well under a second.
fallback_answer() Used when no LLM is available, it fails, or its answer
                  can't be verified against the retrieved text. Conservative:
                  answers from a well-matched field, otherwise says the
                  information wasn't found.

Fields come from modules/text_processing.parse_fields() over each retrieved
chunk, so this works for any document type the cleaner can structure.

In a vault of look-alike documents a question carries words that only say
WHICH document it means ("health", "SBI", "Sunita", a file name). Such a word
is accounted for by the document that contains it (_explained_by_document),
not held against the field: "closing balance in my HDFC account" asks for one
field in the HDFC statement. The same word, missing from another document,
counts against that document's fields — that is how two policies with the
same labels are told apart.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from indicbert.processor import normalize
from indicbert.scripts import has_indic_script
from modules import query_processing as qp
from modules import text_processing as tp

# The one sentence for "the documents don't say" — main chat and document chat alike,
# and for questions that have nothing to do with the documents (modules/rag).
NOT_FOUND_MESSAGE = "Information not found in the provided document."

_YES_NO_START = re.compile(r"^\s*(do|does|did|is|are|am|was|were|have|has|can|will|should)\b",
                           re.IGNORECASE)
# "Can/Could/Will/Would/Should you tell/give/show me..." is a polite request
# for a field's value, not a real yes/no question — it would otherwise be
# forced off the instant, verbatim direct_answer() path (and even
# fallback_answer's yes/no branch) for no reason, despite plainly naming
# the field wanted (e.g. "Can you tell me my policy number?").
_POLITE_REQUEST = re.compile(
    r"^\s*(can|could|will|would|should)\s+you\s+(please\s+)?"
    r"(tell|give|show|share|provide|let\s+me\s+know)\b", re.IGNORECASE)
EMPTY_VALUES = {"", "-", "--", "n/a", "na", "nil", "none"}
# Words that sit in many different field labels ("Policy Number", "Start
# Date", "Patient Name"): a label matched through nothing else doesn't say
# WHICH field is wanted.
_GENERIC_LABEL_WORDS = {qp.stem(normalize(w)) for w in (
    "number", "no", "date", "name", "id", "code", "type", "amount",
    "संख्या", "क्रमांक", "नंबर", "तिथि", "दिनांक", "नाम", "नाव", "राशि", "रक्कम", "कोड", "प्रकार")}


@dataclass
class FieldMatch:
    field: dict
    chunk: dict
    phrase: bool
    covered: set        # question words the field's label names
    uncovered: set      # question words nothing accounts for
    explained: set      # question words the label doesn't name but the document does

    @property
    def rank(self) -> tuple:
        return (self.phrase, len(self.covered), -len(self.uncovered),
                -len(qp.content_terms(self.field["label"])))


_NON_WORD = re.compile(rf"[^\w{qp.INDIC_CHARS}]+")
_HEADING_MAX_WORDS = 8


def _normalise(text: str) -> str:
    # Indian-script letters are kept explicitly: \w alone treats their vowel
    # signs as non-word characters and would split every word in two.
    return " " + " ".join(_NON_WORD.sub(" ", text.lower()).split()) + " "


def _expand(stems: set[str]) -> set[str]:
    expanded = set(stems)
    for s in stems:
        expanded |= qp._SYNONYMS.get(s, set())
    return expanded


def _is_heading(line: str) -> bool:
    """A title or section name: short, no sentence punctuation, and not the
    " | " header row the cleaner makes of a table."""
    line = line.strip()
    return (bool(line) and len(line.split()) <= _HEADING_MAX_WORDS
            and not line.endswith((".", "!", "?")) and " | " not in line)


def _identity_stems(chunk: dict) -> set[str]:
    """
    Stems of the words that say which document a chunk belongs to and whom or
    what it is about: its file name and category, its headings and the VALUES
    of its fields ("Sunita Bhutkar", "SBI") — never a field's label, so "date"
    in "Start Date" can't explain away a question about some other date.
    """
    filename = chunk.get("filename") or ""
    parts = [filename]
    for line in chunk["text"].splitlines():
        fields = tp.parse_fields(line)
        if fields:
            parts.extend(field["value"] for field in fields)
        elif _is_heading(line):
            parts.append(line)
    tokens = qp.subtokens(qp.tokenize(" ".join(parts)))
    stems = {qp.stem(t) for t in tokens if t not in qp.STOPWORDS}
    return stems | qp.category_name_terms(chunk.get("category"))


def _explained_by_document(words: set[str], chunk: dict) -> set[str]:
    """Which of the question's `words` the chunk's own document accounts for
    (see _identity_stems). One typo in a word of 4+ letters is tolerated, the
    same as in field labels."""
    identity = _identity_stems(chunk)
    return {w for w in words
            if w in identity or any(abs(len(w) - len(i)) <= 1 and qp.fuzzy_stem_match(w, i)
                                    for i in identity)}


def _only_generic(covered: set[str], explained: set[str]) -> bool:
    """A match that leans on the document to account for some question words
    but names nothing except a generic label word: "warranty number of my
    refrigerator" is not "Serial Number"."""
    return bool(explained) and covered <= _GENERIC_LABEL_WORDS


def is_yes_no(question: str) -> bool:
    if _POLITE_REQUEST.match(question):
        return False
    return bool(_YES_NO_START.match(question))


def _matches(question: str, chunks: list[dict]) -> list[FieldMatch]:
    question_stems = set(qp.content_terms(question))
    question_norm = _normalise(question)
    matches = []
    for chunk in chunks:
        # A word that only names the document's own category ("insurance"
        # in an Insurance document) doesn't say which field is wanted — nor
        # does any other word that only says which document is meant.
        category_stems = qp.category_name_terms(chunk.get("category"))
        specific = question_stems - category_stems or question_stems
        document_words = _explained_by_document(specific, chunk)
        for field in tp.parse_fields(chunk["text"]):
            if field["value"].strip().lower() in EMPTY_VALUES:
                continue
            label_stems = _expand(set(qp.content_terms(field["label"])))
            covered = {s for s in specific
                      if any(qp.fuzzy_stem_match(s, ls) for ls in label_stems)}
            if not covered:
                continue
            label_norm = _normalise(field["label"]).strip()
            phrase = len(label_norm) >= 3 and f" {label_norm} " in question_norm
            explained = document_words - covered
            matches.append(FieldMatch(field, chunk, phrase, covered,
                                      specific - covered - explained, explained))
    matches.sort(key=lambda m: m.rank, reverse=True)
    return matches


def _well_matched(match: FieldMatch) -> bool:
    """At most one specific question word left unexplained, and only when at
    least two others are covered ("vehicle registration number" -> Registration
    Number is fine; "vehicle color" -> Vehicle is not)."""
    return (len(match.uncovered) <= max(0, len(match.covered) - 1)
            and not _only_generic(match.covered, match.explained))


def _phrase(match: FieldMatch, question: str = "") -> str:
    field, value = match.field, match.field["value"]
    if has_indic_script(question):
        # An English sentence around a Hindi/Tamil label reads badly; the
        # document's own "label: value" reads naturally in any language.
        label = f"{field['row']} — {field['header']}" if field["row"] and field["header"] else field["label"]
        return f"{label}: {value}"
    if field["row"] and field["header"]:
        return _sentence(f"The {field['header']} for {field['row']} is {value}")
    return _sentence(f"Your {field['label']} is {value}")


def _sentence(text: str) -> str:
    return text if text.rstrip().endswith((".", "!", "?", ")")) else text + "."


def _context_cover(match: FieldMatch) -> int:
    """How many of the question words this field's label left unexplained
    appear elsewhere in the field's own chunk (synonyms included)."""
    chunk_stems = _expand(set(qp.content_terms(match.chunk["text"])))
    return len({s for s in match.uncovered if s in chunk_stems})


def _answer_from(matches: list[FieldMatch], question: str = "",
                 style: str | None = None) -> tuple[str, list[dict]]:
    """
    One field, or — when the top-ranked matches disagree on the actual
    VALUE — each one, attributed to its source, rather than silently
    picking one via an incidental tie-break (label word count, chunk/field
    order). This applies whether the tied fields come from different
    documents (e.g. two uploaded insurance policies) or the same one (e.g.
    a bare "Name" field that matches both the insurer's name and the
    policyholder's name, or "Valid From"/"Valid Upto" both matching a
    paraphrased "when does it expire" via a shared synonym) — a rank tie
    with different values is never safe to resolve by guessing.

    `style`: the question as the user actually wrote it, when `question` is
    its English translation — an Indian-language question gets the document's
    own "label: value", not an English sentence (see _phrase).
    """
    style = question if style is None else style
    best = matches[0]
    peers = [m for m in matches if m.rank == best.rank]
    values = {m.field["value"] for m in peers}
    if len(values) > 1:
        # A question word the field LABEL doesn't explain can still single
        # out one document: "स्वास्थ्य" / "health" in "health insurance policy
        # number" isn't part of either "Policy Number" label, but only the
        # health policy's own text contains it. Only a strict winner counts —
        # otherwise it's genuinely ambiguous and every value is shown.
        covers = [_context_cover(m) for m in peers]
        winners = [m for m, c in zip(peers, covers) if c == max(covers)]
        if max(covers) > 0 and len({m.field["value"] for m in winners}) == 1:
            return _phrase(winners[0], style), [winners[0].chunk]
        lines, used, seen = [], [], set()
        for m in peers:
            key = (m.chunk["document_id"], m.field["value"])
            if key in seen:
                continue
            seen.add(key)
            lines.append(f"• {m.chunk['filename']} (page {m.chunk['page_number']}): "
                         f"{m.field['label']} — {m.field['value']}")
            used.append(m.chunk)
        return "I found more than one possible value for this:\n" + "\n".join(lines), used
    return _phrase(best, style), [best.chunk]


def direct_answer(question: str, chunks: list[dict],
                  style: str | None = None) -> tuple[str, list[dict]] | None:
    """A verbatim field answer when the question explicitly names the field,
    else None (the question goes to the LLM instead)."""
    if is_yes_no(question):
        return None
    matches = _matches(question, chunks)
    if not matches or not matches[0].phrase or not _well_matched(matches[0]):
        return None
    return _answer_from(matches, question, style)


def _line_matches(question: str, chunks: list[dict]) -> list[tuple[tuple, str, dict]]:
    """
    Whole lines of retrieved text that account for the question's specific
    words by the same rule as fields (_well_matched), best first — for
    prose, where there's no "Label: value" field to match. Stricter than
    field matching on typos: only words of 5+ letters are fuzzy-matched,
    since a long prose line has far more words for a short term to
    accidentally be one letter away from ("cost" vs "most").
    """
    question_stems = set(qp.content_terms(question))
    if not question_stems:
        return []
    results = []
    for chunk in chunks:
        category_stems = qp.category_name_terms(chunk.get("category"))
        specific = question_stems - category_stems or question_stems
        document_words = _explained_by_document(specific, chunk)
        for line in chunk["text"].splitlines():
            line = line.strip()
            if len(line) < 8:
                continue
            line_stems = _expand(set(qp.content_terms(line)))
            covered = {s for s in specific
                      if s in line_stems
                      or (len(s) >= 5 and any(qp.fuzzy_stem_match(s, ls) for ls in line_stems))}
            explained = document_words - covered
            uncovered = specific - covered - explained
            if (covered and len(uncovered) <= max(0, len(covered) - 1)
                    and not _only_generic(covered, explained)):
                results.append(((len(covered), -len(uncovered)), line, chunk))
    results.sort(key=lambda r: r[0], reverse=True)
    return results


def _quoted_lines_answer(question: str, chunks: list[dict]) -> tuple[str, list[dict]]:
    """The best-matching line(s) of the document itself, quoted verbatim —
    nothing is paraphrased, so nothing can be invented — or not found."""
    lines = _line_matches(question, chunks)
    if not lines:
        return NOT_FOUND_MESSAGE, []
    best_rank = lines[0][0]
    picked, used = [], []
    for rank, line, chunk in lines:
        if rank != best_rank or len(picked) >= 2:
            break
        if line in picked:
            continue
        picked.append(line)
        if chunk not in used:
            used.append(chunk)
    quoted = "\n".join(f'"{line}"' for line in picked)
    return f"Here is what the document says about this:\n{quoted}", used


def fallback_answer(question: str, chunks: list[dict],
                    style: str | None = None) -> tuple[str, list[dict]]:
    """The no-LLM answer: a well-matched field, else the document's own
    best-matching line(s) quoted verbatim, else not found. `style` as in
    _answer_from()."""
    matches = [m for m in _matches(question, chunks) if _well_matched(m)]
    if not matches:
        return _quoted_lines_answer(question, chunks)

    if is_yes_no(question):
        # "Do I have roadside assistance?" -> the matched row's yes/no cell.
        best = matches[0]
        row = best.field["row"] or best.field["label"]
        cells = [m for m in _matches(question, [best.chunk])
                 if (m.field["row"] or m.field["label"]) == row]
        verdict = next((m.field["value"] for m in cells
                        if m.field["value"].strip().lower() in {"yes", "no"}), None)
        if verdict:
            details = "; ".join(f"{m.field['header']}: {m.field['value']}"
                                for m in cells if m.field["header"])
            return f"{verdict.capitalize()} — {row}" + (f" ({details})." if details else "."), [best.chunk]

    return _answer_from(matches, question, style)
