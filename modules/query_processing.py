"""
Question normalisation shared by keyword retrieval, grounding checks and the
extractive fallback.

    "What is my vehicle registration number?"
        -> content terms {vehicle, registration, number}
    "When does my insurance expire?"
        -> {insurance, expire} + expansions {expiry, expiration, valid}

The original question is always kept too (semantic search embeds it as-is).
Nothing here is specific to one document type.
"""

from __future__ import annotations

import re

import config
from indicbert.processor import normalize
from indicbert.service import subword_pieces

STOPWORDS = {normalize(w) for w in {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "am", "do", "does", "did",
    "i", "me", "my", "mine", "we", "our", "you", "your", "it", "its", "this", "that",
    "these", "those", "of", "for", "to", "in", "on", "at", "by", "with", "from", "as",
    "and", "or", "what", "wat", "whats", "when", "where", "which", "who", "whom", "whose", "how",
    "why", "can", "could", "would", "should", "will", "shall", "may", "might", "must",
    "please", "tell", "show", "give", "find", "get", "let", "know", "about", "any",
    "there", "here", "have", "has", "had", "much", "many", "some", "all", "per",
    "mentioned", "listed", "written", "given", "stated", "document", "documents",
    "uploaded", "file", "files", "detail", "details", "info", "information", "also",
    # Hindi and Marathi question/function words — the same role as the
    # English ones above ("what", "is", "my", "document"...): they say how a
    # question is asked, not which field it's about.
    "क्या", "है", "हैं", "था", "थी", "थे", "का", "की", "के", "को", "में", "से", "पर", "और",
    "या", "मेरा", "मेरी", "मेरे", "मुझे", "यह", "वह", "ये", "वो", "इस", "उस", "कौन", "कब",
    "कहाँ", "कहां", "कैसे", "कितना", "कितनी", "कितने", "बताओ", "बताइए", "बताएं", "बताएँ",
    "दिखाओ", "भी", "तो", "ही", "हो", "दस्तावेज़", "दस्तावेज", "फ़ाइल", "फाइल", "जानकारी",
    "तक", "करना", "करें", "करे", "होगा", "होगी", "होंगे", "हुआ", "हुई", "गया", "गई", "गए",
    "दी", "दिया", "मिला", "मिली", "मिले", "रहा", "रही", "रहे", "लिए", "सी", "सा", "वाला", "वाली",
    "काय", "आहे", "आहेत", "माझा", "माझी", "माझे", "मला", "चा", "ची", "चे", "ला", "ने",
    "आणि", "किंवा", "हा", "हे", "कोण", "केव्हा", "कधी", "कुठे", "कसे", "किती", "सांगा", "मध्ये",
    "होईल", "झाले", "दिले", "पर्यंत",
}}

# Small, general-purpose expansions (a question word -> other words a
# document might use for the same thing). Keys and values are compared by
# stem, so plural/tense variants are covered automatically.
_SYNONYM_GROUPS = [
    {"expire", "expiry", "expiration", "expires", "expired", "valid", "validity"},
    {"start", "begin", "commencement", "commence", "effective", "issued", "issue"},
    {"renew", "renewal", "renewed"},
    {"amount", "total", "cost", "price", "fee", "charge", "charges", "payable"},
    {"phone", "mobile", "contact", "telephone", "tel", "helpline"},
    {"birth", "dob", "born"},
    {"doctor", "physician", "dr"},
    {"medicine", "medication", "medicines", "drug", "tablet", "tab", "prescribed",
     "prescription", "rx", "dose", "dosage"},
    {"warranty", "guarantee"},
    {"color", "colour"},
    {"cover", "coverage", "covered", "included"},
    {"limit", "maximum", "cap", "upto"},
    {"identity", "identification", "id"},
    {"address", "residence"},
    {"name", "holder"},
    {"insurer", "provider", "company", "insurance"},
    # "प्रवेश शुल्क" translates to "entrance fee"; the document says "registration fee".
    {"registration", "enrollment", "enrolment", "entry", "entrance", "admission"},
]

_CATEGORY_TRIGGERS = {
    "Insurance": {"insurance", "insured", "insurer", "policy", "premium", "idv", "claim",
                  "nominee", "coverage", "cover",
                  "बीमा", "बीमे", "विमा", "पॉलिसी", "प्रीमियम", "बीमाधारक", "नामांकित", "दावा"},
    "Warranty": {"warranty", "guarantee", "वारंटी", "गारंटी", "हमी"},
    "Medical": {"prescription", "prescribed", "doctor", "medicine", "medication", "patient",
                "hospital", "diagnosis", "tablet", "dosage", "clinic", "medical",
                "दवा", "दवाई", "डॉक्टर", "मरीज़", "निदान", "अस्पताल", "पर्चा", "बीमारी",
                "औषध", "रुग्ण", "दवाखाना"},
    "Bank": {"bank", "account", "ifsc", "balance", "transaction", "statement", "cheque",
             "deposit", "loan", "branch",
             "बैंक", "बँक", "खाता", "खाते", "खातेदार", "शाखा", "जमा", "ऋण", "कर्ज"},
    "Property": {"property", "deed", "land", "plot", "flat", "lease", "rent",
                 "संपत्ति", "मालमत्ता", "खरेदीखत", "भाडे", "भाडेकरार", "किराया", "जमीन",
                 "ज़मीन", "प्लॉट"},
    "Education": {"degree", "marks", "university", "college", "school", "grade", "semester",
                  "cgpa", "transcript",
                  "विद्यालय", "अंक", "परीक्षा", "छात्र", "परिणाम", "गुण", "शाळा", "विश्वविद्यालय"},
    "Identity": {"aadhaar", "passport", "pan", "licence", "license", "voter", "identity",
                 "आधार", "पैन", "पासपोर्ट", "मतदाता"},
}

# Each category's own name in Hindi/Marathi. Like "insurance" in an English
# question, the word "बीमा" in a question about an insurance document only
# names the kind of document — it doesn't say which FIELD is wanted — so
# modules/extractive.py sets it aside the same way (category_name_terms()).
_CATEGORY_NAMES = {
    "Insurance": {"बीमा", "बीमे", "विमा", "विम्याचा"},
    "Warranty": {"वारंटी"},
    "Medical": {"चिकित्सा", "वैद्यकीय"},
    "Bank": {"बैंक", "बँक"},
    "Property": {"संपत्ति", "मालमत्ता"},
    "Education": {"शिक्षा", "शिक्षण"},
    "Identity": {"पहचान", "ओळख"},
}


def category_name_terms(category: str | None) -> set[str]:
    """The terms that just name `category` (in English, Hindi or Marathi)."""
    return set(content_terms(category or "")) | {normalize(w) for w in _CATEGORY_NAMES.get(category, ())}

_MONTHS = {"january": "jan", "february": "feb", "march": "mar", "april": "apr",
           "june": "jun", "july": "jul", "august": "aug", "september": "sep",
           "sept": "sep", "october": "oct", "november": "nov", "december": "dec"}

# Every Indian script IndicBERT covers sits in one contiguous Unicode range
# (Devanagari U+0900 through Malayalam U+0D7F, plus Sinhala). The two danda
# marks "।" "॥" are sentence punctuation and are left out so "है।" and "है"
# are the same word; zero-width (non-)joiners occur inside real words.
INDIC_CHARS = "\u0900-\u0963\u0966-\u0dff\u200c\u200d"
_TOKEN = re.compile(rf"[a-z0-9]+(?:[.,/\-][a-z0-9]+)*|[{INDIC_CHARS}]+")
_INDIC_WORD = re.compile(rf"[{INDIC_CHARS}]{{2,}}")

# Prefix for IndicBERT sub-word terms, so a sub-word never collides with a
# whole-word term of the same spelling.
SUBWORD_PREFIX = "§"


def tokenize(text: str) -> list[str]:
    """Lower-cased tokens. Identifiers like "MSI/MOT/2026/220987" or
    "09-Feb-2027" stay whole; words in any Indian script (Hindi, Marathi,
    Bengali, Tamil, Telugu...) are kept whole, in one Unicode form
    (indicbert/processor.normalize) so a word typed or OCR'd with a
    differently-encoded letter still matches."""
    return [_MONTHS.get(t, t) for t in _TOKEN.findall(normalize(text).lower())]


def is_word_term(term: str) -> bool:
    """A term that's a real word rather than a number/identifier: alphabetic
    English, or a word in an Indian script — whose vowel signs make Python's
    str.isalpha() False, so isalpha() alone would miss every Hindi or Tamil
    word."""
    return term.isalpha() or bool(_INDIC_WORD.fullmatch(term))


def indic_subword_terms(text: str) -> list[str]:
    """
    IndicBERT's sub-words (indicbert/service.subword_pieces) for
    the Indian-language, non-stopword words in `text`, each prefixed with
    SUBWORD_PREFIX. These let keyword search match different forms of the
    same word — "पॉलिसी"/"पॉलिसियों", or a Tamil noun with a case suffix —
    which whole-word matching can't, since Indian languages attach so much
    to the word itself. [] when IndicBERT isn't installed, so keyword search
    then simply falls back to whole words.
    """
    terms = []
    for token in tokenize(text):
        if token in STOPWORDS or not _INDIC_WORD.fullmatch(token):
            continue
        terms.extend(SUBWORD_PREFIX + piece for piece in subword_pieces(token))
    return terms


def subtokens(tokens: list[str]) -> set[str]:
    """Tokens plus the pieces of compound ones ("09-feb-2027" -> 09, feb, 2027)."""
    parts = set(tokens)
    for token in tokens:
        parts.update(p for p in re.split(r"[.,/\-]", token) if p)
    return parts


def stem(word: str) -> str:
    """Crude but predictable stemming: drop a plural 's', keep 8 letters.
    expiration/expiry -> "expiration"[:8]="expirati"/"expiry", registration
    /registered -> "registra"/"registere"[:8]="register". 8, not a shorter
    prefix, specifically to avoid collisions between different real field-
    label words that share a short prefix — "premium"/"premises" both
    stayed whole words at 5 chars ("premi"/"premi", identical); at 8 they
    stay "premium"/"premise" (distinct). Typo tolerance for genuinely
    misspelled words still comes from fuzzy_stem_match's edit-distance
    check below, not from this truncation."""
    if not word.isascii() or not word.isalpha():
        return word
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    return word[:8]


_SYNONYMS: dict[str, set[str]] = {}
for _group in _SYNONYM_GROUPS:
    _stems = {stem(w) for w in _group}
    for _s in _stems:
        _SYNONYMS.setdefault(_s, set()).update(_stems - {_s})


def edit_distance(a: str, b: str) -> int:
    """
    Damerau-Levenshtein distance: insertions/deletions/substitutions, PLUS
    an adjacent-letter transposition counted as a single edit rather than
    two substitutions. That distinction matters here: "registartion" (typo
    of "registration") differs from it by exactly one transposed pair
    ("ar"/"ra") and should read as one small typo, while "premium" and
    "premises" differ by two substituted letters that are NOT the same pair
    swapped — a real difference, not a typo of each other. Treating both as
    "distance 2" (plain Levenshtein) made them indistinguishable; counting
    the transposition as 1 edit does not.
    """
    if a == b:
        return 0
    if abs(len(a) - len(b)) > 2:
        return 99
    len_a, len_b = len(a), len(b)
    d = [[0] * (len_b + 1) for _ in range(len_a + 1)]
    for i in range(len_a + 1):
        d[i][0] = i
    for j in range(len_b + 1):
        d[0][j] = j
    for i in range(1, len_a + 1):
        for j in range(1, len_b + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[len_a][len_b]


def fuzzy_stem_match(a: str, b: str) -> bool:
    """
    True for identical stems, or ones a single typo apart — one
    substitution, one insertion/deletion, or one adjacent-letter
    transposition (edit_distance <= 1). Deliberately tight regardless of
    word length: a looser threshold (previously 2 for longer stems) let
    unrelated real words that happen to share a long prefix — "premium"/
    "premises", "account"/"accountant" — pass as if they were typos of the
    same word. Never fuzzes non-alphabetic stems (identifiers, numbers) —
    those must match exactly — nor words under 4 letters: one edit away
    from a 2-3 letter word is almost anything ("rx" vs "rs" from "Rs.
    14,780", "fee" vs "feb" from a date), which put an insurance policy
    above the prescription for "what medicine was prescribed?".
    """
    if a == b:
        return True
    if not a.isalpha() or not b.isalpha() or min(len(a), len(b)) < 4:
        return False
    return edit_distance(a, b) <= 1


def content_terms(text: str) -> list[str]:
    """Stemmed, stopword-free terms in their original order (duplicates kept)."""
    return [stem(t) for t in tokenize(text) if t not in STOPWORDS]


def query_terms(question: str) -> dict[str, float]:
    """Retrieval terms with weights: 1.0 for words in the question, 0.5 for
    synonym expansions and IndicBERT sub-words not already present."""
    terms = {t: 1.0 for t in content_terms(question)}
    for term in list(terms):
        for synonym in _SYNONYMS.get(term, ()):
            terms.setdefault(synonym, 0.5)
    for piece in indic_subword_terms(question):
        terms.setdefault(piece, 0.5)
    return terms


def query_phrases(question: str) -> list[tuple[str, str]]:
    """Adjacent content-term pairs ("registration number") for phrase matching."""
    terms = content_terms(question)
    return [(a, b) for a, b in zip(terms, terms[1:]) if a != b]


def detect_category(question: str) -> str | None:
    """The category the question clearly points at, or None when unclear."""
    stems = set(content_terms(question))
    scores = {cat: len(stems & {stem(normalize(w)) for w in words})
              for cat, words in _CATEGORY_TRIGGERS.items()}
    best = max(scores, key=scores.get)
    if scores[best] == 0 or list(scores.values()).count(scores[best]) > 1:
        return None
    return best if best in config.CATEGORIES else None


# A question can be clearly about "the document(s)" while containing almost
# no other lexical signal ("tell me about the document?" — content_terms()
# strips "tell"/"document" as stopwords, since they're not useful for
# FIELD matching in modules/extractive.py, which would otherwise leave
# nothing for modules/retrieval.has_keyword_evidence() to find and wrongly
# send the question down the general-knowledge path in modules/rag.py).
# This checks the raw question text instead, purely as a routing signal.
_DOCUMENT_REFERENCE = re.compile(
    r"\b(document|documents|docs?|file|files|upload(ed|s)?|attachment|paperwork|"
    r"scan|scanned|pdf)\b", re.IGNORECASE)

# Whole-document overview/summary requests — answered from ALL of the
# user's chunks (modules/rag._summarize), not the usual top-K-most-
# relevant-to-one-fact retrieval, since there's no single fact being asked
# for. Deliberately broad: a false positive here just produces a harmless
# summary; a false negative sends a summary request down the strict
# fact-lookup path, which is the worse failure mode.
_SUMMARY_INTENT = re.compile(
    r"\b(summar(y|ize|ise)|overview|recap|synopsis|highlights?|key\s*points?|"
    r"walk\s+me\s+through|go\s+over|(give|provide)\s+(me\s+)?(a\s+)?(summary|overview|"
    r"details?|breakdown|rundown)|what('?s| is| does)\s+(this|the|it|that)\s*"
    r"(document|file|say|contain|cover|about)|tell\s+me\s+about|describe\s+(this|the|it|that)|"
    r"explain\s+(this|the|it|that)\s*(document|file)?|what\s+do\s+(i|you)\s+have|"
    r"what\s+is\s+in\s+(this|the|my))", re.IGNORECASE)


# Plain substring check, not a \b regex: \b misplaces word boundaries in
# Indian scripts (it treats vowel signs as non-word characters).
_INDIC_DOCUMENT_WORDS = ("दस्तावेज़", "दस्तावेज", "फ़ाइल", "फाइल", "कागज़", "कागज",
                         "कागदपत्र", "पीडीएफ")


def mentions_documents(question: str) -> bool:
    question = normalize(question)
    return (bool(_DOCUMENT_REFERENCE.search(question))
            or any(normalize(word) in question for word in _INDIC_DOCUMENT_WORDS))


def wants_summary(question: str) -> bool:
    return bool(_SUMMARY_INTENT.search(question))


# "Create a plan from this document", "make a date-wise plan", "organize this
# information", "make a timetable" — the document turned into a plan, schedule or
# checklist (modules/plan), not one fact looked up. Kept apart from questions ABOUT a
# plan the document names ("what is my plan name?", "which plan did I buy?").
_PLAN_NOUN = (r"(?:plans?|planner|s(?:c|ch|h)edule?s?|time[\s-]?tab(?:le|el)s?|it[ie]n[ae]r[ae]r?y|itenary|"
              r"agenda|road\s?map|routine|timeline|check[\s-]?list|to[\s-]?do(?:\s+list)?|"
              r"action\s+items?|calendar|day[\s-]?by[\s-]?day|programme)")
_PLAN_STRONG_VERB = (r"(?:create|creat|make|prepare|generate|build|draft|draw\s+up|design|write|set\s+up|"
                     r"put\s+together|come\s+up\s+with|plan\s+out|convert|turn|transform|change|"
                     r"organi[sz]e|arrange|structure|format|lay\s+out|break\s+down|frame|form)")
_PLAN_WEAK_VERB = r"(?:give|show|get|need|want|suggest|provide|list|display|share|send)"
# a plan noun that names the plan's own kind, so even a weak verb asks for one
_PLAN_KIND_NOUN = (r"(?:s(?:c|ch|h)edule?s?|time[\s-]?tab(?:le|el)s?|it[ie]n[ae]r[ae]r?y|itenary|agenda|"
                   r"road\s?map|routine|timeline|check[\s-]?list|to[\s-]?do(?:\s+list)?|action\s+items?|"
                   r"(?:action|study|revision|exam|travel|trip|tour|medicine|medication|treatment|dosage|"
                   r"dose|renewal|payment|work|project|diet|exercise|workout|weekly|daily|monthly|"
                   r"(?:date|day|week|month)[\s-]?wise|step[\s-]?by[\s-]?step)\s+plans?)")
# "plan name", "plan number" ...: something the document calls its plan
_PLAN_FIELD = re.compile(r"\bplans?\s+(?:name|number|no|type|id|code|details?|amount|premium|cover(?:age)?|"
                         r"value|holder|validity|benefits?|features?|price|cost|tenure|term)\b", re.IGNORECASE)
_PLAN_OBJECT = (r"(?:information|info|details?|data|content|contents|text|everything|points|it|this|that|"
                r"them|these|matches|fixtures|games|events|dates|deadlines|medicines?|medications?|"
                r"tablets|doses|steps|tasks|things|items|activities|topics|chapters|lessons|visits|"
                r"appointments|payments|renewals)")
_PLAN_INTENT = re.compile(
    rf"\b{_PLAN_STRONG_VERB}\b(?:\W+\w+){{0,6}}?\W+{_PLAN_NOUN}\b"
    rf"|\b{_PLAN_WEAK_VERB}\b(?:\W+\w+){{0,6}}?\W+{_PLAN_KIND_NOUN}\b"
    rf"|\b{_PLAN_KIND_NOUN}\b(?!\s+(?:name|number|no|type|id)\b)"
    r"|\b(?:date|day|week|month|time)[\s-]*wise\b|\bstep[\s-]*by[\s-]*step\b"
    r"|\b(?:chronological(?:ly)?|in\s+(?:date|time)\s+order|order\s+of\s+(?:dates?|time)|by\s+date|"
    r"in\s+(?:a\s+)?(?:table|tabular\s+form)|(?:into|as)\s+a\s+table|tabulate)\b"
    rf"|\b(?:organi[sz]e|arrange|structure|sort|order|sequence|tabulate|categori[sz]e)\s+"
    rf"(?:(?:all\s+)?(?:of\s+)?(?:this|the|that|these|my|all|its)\s+)?(?:\w+\s+)?{_PLAN_OBJECT}\b"
    r"|\bwhat\s+(?:should|do|must)\s+i\s+do\s+(?:and|&)\s+when\b|\bwhat\s+to\s+do\s+(?:and|&)\s+when\b"
    r"|(?:^|\b(?:help\s+me|how\s+(?:should|do|can)\s+i|can\s+you|could\s+you|please|let'?s)\s+)"
    r"plan\s+(?:out\s+)?(?:my|our|this|the|it)\b",
    re.IGNORECASE)
# "sort my documents by date" is about the library (modules/catalog), not a plan.
_LIBRARY_ORDER = re.compile(r"\b(?:sort|order|organi[sz]e|arrange|list|categori[sz]e|show|display|give|get)\s+"
                            r"(?:me\s+)?(?:all\s+)?(?:of\s+)?(?:my|the|all)?\s*(?:documents|docs|files|uploads)\b",
                            re.IGNORECASE)
# Unambiguous "make me a timetable/schedule" words: safe to trigger on their own, the
# same way English's _PLAN_KIND_NOUN does.
_INDIC_PLAN_KIND_WORDS = ("समय सारणी", "समय-सारणी", "टाइम टेबल", "टाइमटेबल", "शेड्यूल", "वेळापत्रक")
# "योजना" (scheme/plan — also the word in most government scheme NAMES, e.g. "आवास
# योजना"), "कार्यक्रम" (programme — also an ordinary word for "the NGAP programme"
# the document is ABOUT), "नियोजन" (planning) and "दिनचर्या" (routine) are too common
# as plain content words to trigger a plan on their own (unlike English, where the
# matching _PLAN_NOUN/_PLAN_KIND_NOUN entries need a nearby verb too — see
# _PLAN_INTENT); an ordinary question that happens to name a "योजना"/"कार्यक्रम" the
# document describes must not be redirected into building a whole plan from it. They
# count only together with a Hindi/Marathi verb that actually asks to MAKE one.
_INDIC_PLAN_AMBIGUOUS_WORDS = ("योजना", "कार्यक्रम", "नियोजन", "दिनचर्या")
_INDIC_PLAN_VERBS = ("बनाओ", "बनाइए", "बनाईए", "बनाएं", "बनायें", "बनवाओ", "बनवाइए", "बना दो", "बना दीजिए",
                    "तैयार करो", "तैयार कीजिए", "तैयार करें", "तैयार कर दो", "दीजिए", "दीजिये", "दे दो",
                    "दिखाओ", "दिखाइए", "दिखाएं", "व्यवस्थित करो", "व्यवस्थित कीजिए", "क्रमबद्ध करो",
                    "बनवा", "बनव", "तयार करा", "द्या", "दाखवा", "मांडा")
# An insurance "policy schedule" / "schedule of benefits" is a part of the document,
# not a plan — unless the user says to make one.
_DOCUMENT_SCHEDULE = re.compile(r"\bpolicy\s+schedule\b|\bschedule\s+(?:of\s+(?:benefits|premiums?|charges|fees|"
                                r"rates|cover|insurance)|no|number|code|id)\b", re.IGNORECASE)
_PLAN_MADE = re.compile(rf"\b{_PLAN_STRONG_VERB}\b(?:\W+\w+){{0,6}}?\W+{_PLAN_NOUN}\b", re.IGNORECASE)


# "How much total money is due?", "Add all pending bills", "How much do I need to pay?",
# "What is the total outstanding amount?" — amounts added up in code (modules/calculate).
# Not "what is the total amount?" or "how much is my premium?": one value the document
# states, which its own field answers exactly.
_MONEY_WORDS = (r"(?:bills?|amounts?|payments?|dues|expenses?|charges|fees|invoices?|money|costs?|premiums?|emis?|"
                r"receipts?|spend(?:ing)?|purchases?|rent|balances?|items|products|entries)")
_CALCULATION_INTENT = re.compile(
    rf"\b(?:(?:add|sum|tally|calculate|compute)\s+(?:up\s+)?|total\s+(?:up|all|my|of)\s+)"
    rf"(?:(?:all|the|my|of|these|every)\s+)*(?:\w+\s+){{0,3}}?{_MONEY_WORDS}\b"
    r"|\bhow\s+much\b(?:\s+\S+){0,7}?\s+(?:due|dues|pending|outstanding|owe|owed|owing|unpaid|overdue|payable|spent|"
    r"spend|paid|pay)\b"
    r"|\btotal\s+(?:\w+\s+){0,2}?(?:due|dues|pending|outstanding|unpaid|overdue|paid|spent|spending|"
    r"expenses?|expenditure|bills?|money|owed)\b"
    rf"|\b(?:all|every)\s+(?:of\s+)?(?:my\s+|the\s+)?(?:pending|unpaid|due|overdue|outstanding|paid)\s+{_MONEY_WORDS}"
    r"|\bsum\s+of\b|\bgrand\s+total\b|\bwhat\s+do\s+i\s+owe\b|\bhow\s+much\s+do\s+i\s+owe\b",
    re.IGNORECASE)
_INDIC_CALCULATION_WORDS = ("कुल", "बकाया", "जोड़", "जोड़ो", "कितना देना", "कितने पैसे", "एकूण", "थकबाकी",
                            "किती पैसे", "भरायचे")


def wants_calculation(question: str) -> bool:
    """Is this a request to add up amounts from the documents (modules/calculate)?"""
    text = normalize(question or "")
    if any(normalize(word) in text for word in _INDIC_CALCULATION_WORDS):
        return True
    return bool(_CALCULATION_INTENT.search(text))


# "What is the highest bill?", "average monthly expense", "difference between the billed and
# the paid amount", "what percentage of the premium has been paid?", "total by month" —
# arithmetic over the documents' amounts, worked out in code (modules/calculate.operation)
# rather than by the model. Narrow on purpose: "what is the maximum cover amount?" or
# "minimum balance" is one value a document states, which its own field answers.
_RECORD_WORDS = r"(?:bills?|expenses?|expenditure|invoices?|payments?|purchases?|transactions?|receipts?|dues|spend(?:ing)?)"
_ARITHMETIC_INTENT = re.compile(
    rf"\b(?:highest|largest|biggest|lowest|smallest|cheapest|costliest|most\s+expensive|least\s+expensive)\s+"
    rf"(?:\w+\s+){{0,2}}?(?:{_RECORD_WORDS}|amounts|charges|fees|costs)\b"
    rf"|\b(?:which|what)\s+(?:\w+\s+){{0,2}}?{_RECORD_WORDS}\b.*\b(?:highest|largest|biggest|lowest|smallest|"
    r"cheapest|costliest|most|least)\b"
    rf"|\b(?:average|avg|mean)\s+(?:\w+\s+){{0,2}}?(?:{_RECORD_WORDS}|amounts?|costs?|charges)\b"
    r"|\bon\s+average\b"
    r"|\bdifference\s+(?:between|in)\b.*\b(?:amounts?|bills?|billed|paid|payments?|totals?|invoices?|premiums?|"
    r"prices?|costs?|fees?|charges|balance|expenses?)\b"
    r"|\bcompare\b.*\b(?:amounts?|totals?|bills?|invoices?|payments?|expenses?)\b"
    r"|\b(?:billed|invoiced?)\s+(?:amount\s+)?(?:and|vs\.?|versus|minus)\s+(?:the\s+)?paid\b"
    r"|\bremaining\s+balance\b|\bbalance\s+(?:left\s+)?after\s+(?:\w+\s+){0,2}?payments?\b"
    r"|\b(?:percent(?:age)?|%)\b.*\b(?:paid|pending|due|outstanding|unpaid|remaining|spent)\b"
    rf"|\b(?:total|totals|sum|spent|expenses?)\b.*\b(?:by|per|each)\s+(?:month|category|document|status)\b"
    r"|\b(?:month|category|document|status)[-\s]?wise\s+(?:total|totals|sum|expenses?|bills?|spending)\b",
    re.IGNORECASE)


def wants_arithmetic(question: str) -> bool:
    """Is this a request for arithmetic over the documents' amounts other than a plain
    total — highest / lowest, average, difference, percentage, grouped totals?"""
    return bool(_ARITHMETIC_INTENT.search(normalize(question or "")))


def wants_plan(question: str) -> bool:
    """Is this a request to turn the document into a plan, schedule, timetable,
    itinerary or checklist (modules/plan)?"""
    text = normalize(question or "")
    if any(normalize(word) in text for word in _INDIC_PLAN_KIND_WORDS):
        return True
    if (any(normalize(word) in text for word in _INDIC_PLAN_AMBIGUOUS_WORDS)
            and any(normalize(word) in text for word in _INDIC_PLAN_VERBS)):
        return True
    if _LIBRARY_ORDER.search(text):
        return False
    if not _PLAN_INTENT.search(text):
        return False
    if _DOCUMENT_SCHEDULE.search(text) and not _PLAN_MADE.search(text):
        return False
    # "give me the plan details", "what is the plan premium": the document's plan, asked about
    if _PLAN_FIELD.search(text) and not re.search(
            rf"{_PLAN_KIND_NOUN}|(?:date|day|week)[\s-]*wise", text, re.IGNORECASE):
        return False
    return True


# --------------------------------------------------------------------------- #
# Small talk
# --------------------------------------------------------------------------- #

# Answering general-knowledge questions from the LLM's own training is OFF by default:
# a question that isn't about the documents gets modules/fuzzy_query.NOT_FOUND
# instead (config.ANSWER_GENERAL_QUESTIONS).
_CAPABILITIES_CORE = ("I'm your document assistant. I can search and answer questions about "
                      "anything you've uploaded — specific details, dates, identifiers, amounts, "
                      "names, or a quick summary of what a document covers")


def capabilities_text() -> str:
    general = " — and I can also answer general questions" if config.ANSWER_GENERAL_QUESTIONS else ""
    return f"{_CAPABILITIES_CORE}{general}. What would you like to know?"


CAPABILITIES_TEXT = capabilities_text()


def small_talk_reply(question: str) -> str | None:
    """A brief reply for greetings/small talk (no document search), else None —
    see modules/fuzzy_query.small_talk_reply (typos, repeats, Indian languages)."""
    from modules import fuzzy_query   # here: fuzzy_query imports this module
    return fuzzy_query.small_talk_reply(question)
