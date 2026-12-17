"""
Understanding a question before it reaches retrieval or the LLM: small talk, typos,
and questions too vague to answer. All of it is local and rule-based — no model call.

    small_talk_reply(text) -> str | None
        "Hello, hello.", "hiii", "good mrng", "thnx", "can you hear me?", "नमस्ते",
        "வணக்கம்", "kaise ho" ... -> a short reply. Never searched, never sent to the LLM.
    strip_small_talk(text) -> str
        "hi, what is my policy number please" -> "what is my policy number"
    vocabulary(key, chunks_fn) -> Vocabulary
        The words and field labels of the documents in scope, built once per key
        (the documents' fingerprint) and cached.
    understand(text, vocab, indian=False) -> Understanding
        .text        the question with its typos repaired: "wat is my polcy numbr"
                     -> "what is my policy number" — only ever towards a word that
                     appears in the documents (or the app's own document vocabulary),
                     and never "correcting" a real word ("weather" stays "weather")
        .kind        "clear" | "empty" | "gibberish" | "vague" | "topic"
        .options     for anything but "clear": the questions to offer instead
    clarification(understanding) -> str
        What to say instead of guessing.

The RAG pipeline (modules/rag.py) then answers a clear question from the documents
only, and says NOT_FOUND — exactly — when they don't hold the answer or the question
has nothing to do with them.
"""

from __future__ import annotations

import re
import threading
from collections import Counter, OrderedDict
from dataclasses import dataclass, field

from indicbert.processor import normalize
from modules import query_processing as qp
from modules import text_processing as tp
from modules.extractive import NOT_FOUND_MESSAGE

NOT_FOUND = NOT_FOUND_MESSAGE

# --------------------------------------------------------------------------- #
# Small talk
# --------------------------------------------------------------------------- #

_GREETINGS = {"hi", "hello", "hey", "hiya", "yo", "hola", "howdy", "greetings", "namaste", "namaskar",
              "namaskaram", "vanakkam", "salaam", "salam", "sup", "wassup", "whatsup", "hallo", "helo"}
_DAY_PARTS = {"morning", "mrng", "mornin", "afternoon", "evening", "evng", "night", "day"}
_GOOD = {"good", "gud", "gd", "gm", "ge", "gn"}
_THANKS = {"thanks", "thank", "thanku", "thankyou", "thx", "thnx", "thnks", "tnx", "ty", "tysm",
           "shukriya", "dhanyavad", "dhanyawad", "dhanyavaad", "dhanyawaad", "appreciated"}
_ACKS = {"ok", "okay", "okey", "k", "kk", "cool", "great", "nice", "awesome", "fine", "alright",
         "sure", "perfect", "got", "understood", "noted", "wow", "good"}
_BYES = {"bye", "goodbye", "cya", "tata", "later", "see", "ya", "goodnight"}
_PRESENCE = {"test", "testing", "mic", "check", "one", "two", "three"}
# Words that only fill out a greeting: "hello there", "thanks a lot dear", "hi bot".
_FILLER = {"there", "bot", "assistant", "again", "dear", "sir", "madam", "maam", "mam", "friend",
           "buddy", "bro", "ji", "everyone", "all", "guys", "so", "much", "a", "lot", "you", "u",
           "very", "for", "the", "your", "and", "oh", "ah", "um", "umm", "hmm", "well", "then",
           "once", "more", "my", "man", "team", "help", "chatbot", "ai", "too", "is", "this", "me", "i", "we",
           "it"}   # "got it" — but never stripped from "download it"
_INDIC_GREETINGS = {"नमस्ते", "नमस्कार", "हेलो", "हैलो", "हाय", "प्रणाम", "राम", "वणक्कम",
                    "வணக்கம்", "నమస్కారం", "నమస్తే", "ನಮಸ್ಕಾರ", "നമസ്കാരം", "নমস্কার", "নমস্তে",
                    "નમસ્તે", "ਸਤ", "ਸ੍ਰੀ", "ਅਕਾਲ", "ਨਮਸਤੇ", "सुप्रभात", "शुभ", "प्रभात", "संध्या"}
_INDIC_THANKS = {"धन्यवाद", "शुक्रिया", "आभार", "आभारी", "थैंक्स", "थँक्स", "நன்றி", "ధన్యవాదాలు",
                 "ಧನ್ಯವಾದ", "ಧನ್ಯವಾದಗಳು", "നന്ദി", "ধন্যবাদ", "આભાર", "ਧੰਨਵਾਦ", "बहुत", "खूप", "जी"}

_HOW_ARE_YOU = re.compile(
    r"\b(how\s+(are|r)\s+(you|u|ya)(\s+doing)?|how\s+do\s+you\s+do|how\s+is\s+it\s+going|"
    r"kaise\s+(ho|hai|hain|hen)|kya\s+haal(\s+hai)?|kasa\s+(aahes|ahes|ahat|aahat)|kase\s+aahat)\b"
    r"|कैसे\s+(हो|हैं|है)|क्या\s+हाल|कसे\s+(आहात|आहेस)|எப்படி\s+இருக்க")
_PRESENCE_PHRASE = re.compile(
    r"\b(can\s+(you|u)\s+hear\s+me|(are|r)\s+(you|u)\s+there|(are|r)\s+(you|u)\s+listening|"
    r"is\s+this\s+(working|on)|do\s+(you|u)\s+hear\s+me)\b")
_WHO_ARE_YOU = re.compile(
    r"\b(who\s+(are|r)\s+(you|u)|what\s+(are|r)\s+(you|u)|what\s+(can|do)\s+(you|u)\s+do|"
    r"what\s+is\s+this(\s+app)?|how\s+(can|do)\s+(you|u|i)\s+(help|use\s+this)|help(\s+me)?)\b"
    r"|तुम\s+कौन\s+हो|आप\s+कौन\s+हैं")

_WORD = re.compile(rf"[a-z]+|[{qp.INDIC_CHARS}]+")


def _squash(word: str) -> str:
    """Repeated letters as one: "hiii" -> "hi", "hellooo" -> "helo", "thankss" -> "thanks"."""
    return re.sub(r"(.)\1+", r"\1", word)


def _set_key(words: set[str]) -> set[str]:
    return {_squash(w) for w in words}


_KEYS = {name: _set_key(words) for name, words in {
    "greet": _GREETINGS, "daypart": _DAY_PARTS, "good": _GOOD, "thanks": _THANKS, "ack": _ACKS,
    "bye": _BYES, "presence": _PRESENCE, "filler": _FILLER}.items()}


def _kind_of(word: str) -> str | None:
    """Which small-talk word this is, tolerating stretched letters and one typo."""
    if word in _INDIC_GREETINGS:
        return "greet"
    if word in _INDIC_THANKS:
        return "thanks"
    key = _squash(word)
    for name in ("greet", "thanks", "bye", "daypart", "good", "ack", "presence", "filler"):
        if key in _KEYS[name]:
            return name
    if len(key) >= 5:   # "thnaks", "helloo" squashed, "goodbey": one typo away
        for name in ("greet", "thanks", "bye", "daypart"):
            if any(len(k) >= 5 and qp.edit_distance(key, k) <= 1 for k in _KEYS[name]):
                return name
    return None


def _small_talk_parts(text: str) -> tuple[set[str], list[str]] | None:
    """(the kinds of small talk found, the words left over), or None for an empty text."""
    lowered = normalize(text).lower()
    kinds = set()
    for name, pattern in (("how", _HOW_ARE_YOU), ("presence", _PRESENCE_PHRASE), ("who", _WHO_ARE_YOU)):
        if pattern.search(lowered):
            kinds.add(name)
            lowered = pattern.sub(" ", lowered)
    words = _WORD.findall(lowered)
    if not words and not kinds:
        return None
    rest = []
    for word in words:
        kind = _kind_of(word)
        if kind is None:
            rest.append(word)
        elif kind != "filler":
            kinds.add(kind)
    return kinds, rest


def _capabilities() -> str:
    return qp.capabilities_text()


def small_talk_reply(text: str) -> str | None:
    """A short reply when the whole message is small talk; None otherwise."""
    parts = _small_talk_parts(text)
    if not parts:
        return None
    kinds, rest = parts
    if rest or not kinds:
        return None
    if "who" in kinds:
        return _capabilities()
    if "how" in kinds:
        return "I'm doing well, thank you! What would you like to know about your documents?"
    if "presence" in kinds:
        return "Yes, I can hear you. What would you like to know about your documents?"
    if "thanks" in kinds:
        return "You're welcome! Ask me anything else about your documents."
    if "bye" in kinds:
        return "Goodbye! Come back any time you need something from your documents."
    if "greet" in kinds or "daypart" in kinds:
        return "Hello! " + _capabilities()
    if kinds & {"ack", "good"}:
        return "Okay! Ask me anything else about your documents."
    return None


_EDGE_TALK = {"greet", "thanks", "filler", "good", "daypart", "ack", "bye"}
_EXTRA_EDGE = {"please", "pls", "plz", "kindly", "quickly", "now"}


_EDGE_PUNCTUATION = " ,.!?;:'\"()[]…।"


def strip_small_talk(text: str) -> str:
    """The question inside a friendly wrapper: greetings and fillers before it,
    thanks/please after it. Returns `text` unchanged when nothing is left."""
    tokens = list(re.finditer(rf"[A-Za-z]+|[{qp.INDIC_CHARS}]+|\S", text))
    words = [(m, m.group().lower()) for m in tokens if re.fullmatch(rf"[A-Za-z]+|[{qp.INDIC_CHARS}]+", m.group())]
    if not words:
        return text

    def glued(match) -> bool:
        """Part of a code or number ("HI-2026-7788", "HI2026"): content, never a greeting.
        Only the letters are words here, so without this the "HI" of a policy number
        at the end of a question read as a trailing "hi" and the whole number was cut."""
        piece = (re.search(r"\S*$", text[:match.start()]).group() + match.group()
                 + re.match(r"\S*", text[match.end():]).group())
        return piece.strip(_EDGE_PUNCTUATION).lower() != match.group().lower()

    def edge(item) -> bool:
        match, word = item
        return (word in _EXTRA_EDGE or _kind_of(word) in _EDGE_TALK) and not glued(match)

    def real(span) -> bool:
        # Fillers alone ("all documents", "my policy") are part of the question.
        return any(w in _EXTRA_EDGE or _kind_of(w) not in {"filler", None} for _, w in span)

    start, end = 0, len(words)
    while start < end and edge(words[start]):
        start += 1
    if not real(words[:start]):
        start = 0
    while end > start and edge(words[end - 1]):
        end -= 1
    if not real(words[end:]):
        end = len(words)
    if start == end or (start == 0 and end == len(words)):
        return text
    # whole identifiers at either end ("HI-2026-7788", "7788-HI"), not just their letters
    first = words[start][0].start() - len(re.search(r"(?:[A-Za-z0-9]+[-/_.]?)*$", text[:words[start][0].start()]).group())
    last = words[end - 1][0].end() + len(re.match(r"(?:[-/_.]?[A-Za-z0-9]+)*", text[words[end - 1][0].end():]).group())
    inner = text[first:last]
    tail = text[last:]
    question_mark = "?" if "?" in tail else ""
    return inner.strip(" ,.!-") + question_mark


# --------------------------------------------------------------------------- #
# Vocabulary of the documents in scope
# --------------------------------------------------------------------------- #

# Words the app's own document handling knows — a misspelling of one of these is
# repaired even before a document containing it is uploaded.
_DOMAIN_WORDS = {w for group in qp._SYNONYM_GROUPS for w in group if w.isascii() and w.isalpha()} | {
    w for words in qp._CATEGORY_TRIGGERS.values() for w in words if w.isascii() and w.isalpha()} | {
    "policy", "number", "expiry", "expire", "premium", "registration", "vehicle", "insurance",
    "prescription", "doctor", "medicine", "account", "balance", "statement", "address", "invoice",
    "amount", "total", "date", "name", "holder", "nominee", "passport", "aadhaar", "licence",
    "license", "certificate", "warranty", "serial", "model", "receipt", "bill", "consumer",
    "customer", "phone", "mobile", "email", "birth", "issue", "issued", "valid", "validity",
    "renewal", "agreement", "tenant", "landlord", "rent", "deposit", "salary", "employee",
    "summary", "summarize", "document", "documents", "when", "what", "where", "which", "who", "how"}

# Shorthand people type (and speech recognition never does).
_SHORTHAND = {"wat": "what", "wht": "what", "wut": "what", "whta": "what", "wats": "what is",
              "whats": "what is", "whts": "what is", "wen": "when", "whn": "when", "wer": "where",
              "whr": "where", "hw": "how", "plz": "please", "pls": "please", "u": "you", "ur": "your",
              "abt": "about", "num": "number", "nbr": "number", "nmbr": "number", "numbr": "number",
              "amt": "amount", "addr": "address", "acct": "account", "acc": "account", "regn": "registration",
              "dt": "date", "mob": "mobile", "ph": "phone", "doc": "document", "docs": "documents",
              "expry": "expiry", "polcy": "policy", "plcy": "policy", "insur": "insurance"}

_ASCII_WORD = re.compile(r"[A-Za-z]+")
# A word on its own, not letters inside an identifier ("U123", "MSI/MOT/2026", "MH-12").
_FREE_WORD = re.compile(r"(?<![A-Za-z0-9/_\-])[A-Za-z]+(?![A-Za-z0-9/_\-])")
_GENERIC = {"number", "no", "date", "name", "id", "code", "type", "amount", "value", "detail", "details"}


@dataclass
class Vocabulary:
    words: Counter = field(default_factory=Counter)          # lower-case word -> how often it occurs
    labels: list[tuple[str, str, str]] = field(default_factory=list)   # (field label, filename, category)
    by_first: dict[str, list[str]] = field(default_factory=dict)
    label_words: set[str] = field(default_factory=set)       # the words of the field labels

    def knows(self, word: str) -> bool:
        return word in self.words


def build_vocabulary(chunks: list[dict]) -> Vocabulary:
    vocab = Vocabulary()
    seen_labels = set()
    for chunk in chunks:
        text = chunk.get("text") or ""
        vocab.words.update(w for w in _ASCII_WORD.findall(text.lower()) if len(w) >= 3)
        vocab.words.update(w for w in _ASCII_WORD.findall((chunk.get("filename") or "").lower()) if len(w) >= 3)
        for parsed in tp.parse_fields(text):
            label = (parsed.get("label") or "").strip()
            key = (label.lower(), chunk.get("filename") or "")
            if label and key not in seen_labels and (parsed.get("value") or "").strip():
                seen_labels.add(key)
                vocab.labels.append((label, chunk.get("filename") or "", chunk.get("category") or ""))
                vocab.label_words.update(_ASCII_WORD.findall(label.lower()))
    for word in _DOMAIN_WORDS:
        vocab.words[word] += 1
    for word in vocab.words:
        vocab.by_first.setdefault(word[0], []).append(word)
    return vocab


_cache: OrderedDict = OrderedDict()
_cache_lock = threading.Lock()
_CACHE_SIZE = 16


def vocabulary(key, chunks_fn) -> Vocabulary:
    """The vocabulary for `key` (a fingerprint of the documents in scope), built from
    chunks_fn() the first time and kept until the documents change."""
    with _cache_lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    vocab = build_vocabulary(chunks_fn())
    with _cache_lock:
        _cache[key] = vocab
        while len(_cache) > _CACHE_SIZE:
            _cache.popitem(last=False)
    return vocab


# --------------------------------------------------------------------------- #
# Real-word check: the embedding model's own word list
# --------------------------------------------------------------------------- #

_common_words: set[str] | None = None
_common_lock = threading.Lock()


def _common() -> set[str]:
    """Whole words of the multilingual embedding tokenizer (~49,000 real English words).
    A word in it is a real word, not a typo: it is never "corrected" into a document
    word. Empty when the tokenizer can't be loaded — then only a 1-letter typo is fixed."""
    global _common_words
    if _common_words is not None:
        return _common_words
    with _common_lock:
        if _common_words is None:
            words: set[str] = set()
            try:
                from modules.embeddings import get_embedding_model
                tokenizer = get_embedding_model().tokenizer
                words = {p[1:].lower() for p in tokenizer.get_vocab()
                         if p.startswith("▁") and len(p) > 3 and p[1:].isascii() and p[1:].isalpha()}
            except Exception:
                words = set()
            _common_words = words
    return _common_words


# --------------------------------------------------------------------------- #
# Understanding one question
# --------------------------------------------------------------------------- #

@dataclass
class Understanding:
    text: str
    kind: str = "clear"
    corrections: list[tuple[str, str]] = field(default_factory=list)
    options: list[str] = field(default_factory=list)       # questions to offer
    subject: str = ""                                      # the vague word, or the topic


def _repair(word: str, vocab: Vocabulary, common: set[str]) -> str | None:
    """The document word a misspelt `word` was meant to be, or None."""
    lw = word.lower()
    if lw in _SHORTHAND:
        return _SHORTHAND[lw]
    if len(lw) == 3 and lw not in vocab.words and lw not in qp.STOPWORDS:
        # A word cut short by one letter, completing a field label word: "nam" -> "name".
        completions = [w for w in vocab.label_words if len(w) == 4 and w.startswith(lw)]
        return completions[0] if len(completions) == 1 else None
    if (len(lw) < 4 or lw in vocab.words or lw in qp.STOPWORDS or lw in common
            or _kind_of(lw) in {"greet", "thanks"}):
        return None
    limit = 2 if len(lw) >= 7 and common else 1
    found = []
    for candidate in vocab.by_first.get(lw[0], ()):
        if len(candidate) < 4 or abs(len(candidate) - len(lw)) > limit:
            continue
        distance = qp.edit_distance(lw, candidate)
        if distance <= limit:
            found.append((distance, -vocab.words[candidate], candidate))
    if not found:
        return None
    found.sort()
    best = found[0]
    same_meaning = {qp.stem(best[2])} | qp._SYNONYMS.get(qp.stem(best[2]), set())
    rivals = [f for f in found if f[0] == best[0] and f[1] == best[1] and f[2] != best[2]
              and qp.stem(f[2]) not in same_meaning]
    if rivals:
        return None          # two equally likely words that mean different things: don't guess
    return best[2]


def _match_case(original: str, replacement: str) -> str:
    if original.isupper() and len(original) > 1:
        return replacement.upper()
    if original[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def repair_typos(text: str, vocab: Vocabulary) -> tuple[str, list[tuple[str, str]]]:
    common = _common()
    corrections = []

    def fix(match: re.Match) -> str:
        word = match.group()
        repaired = _repair(word, vocab, common)
        if not repaired or repaired == word.lower():
            return word
        corrections.append((word, repaired))
        return _match_case(word, repaired)

    return _FREE_WORD.sub(fix, text), corrections


def _recognised(term: str, vocab: Vocabulary, common: set[str]) -> bool:
    return (term in vocab.words or term in common or any(ch.isdigit() for ch in term)
            or not term.isascii() or term in _DOMAIN_WORDS)


_KEYBOARD_ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm", "1234567890")


def _looks_random(word: str) -> bool:
    """Keyboard mashing rather than a rare real word: no vowel at all, four
    consonants in a row, or a run along one keyboard row ("asdf", "qwrty")."""
    if not re.search(r"[aeiouy]", word):
        return True
    if re.search(r"[bcdfghjklmnpqrstvwxz]{4,}", word):
        return True
    return len(word) >= 4 and any(word in row for row in _KEYBOARD_ROWS)


def _ask(label: str) -> str:
    return f"What is the {label}?"


def _label_options(word: str, vocab: Vocabulary, limit: int = 6) -> list[str]:
    """The fields whose label contains `word`: "number" -> Policy Number, Consumer No. ..."""
    stems = {qp.stem(word)} | qp._SYNONYMS.get(qp.stem(word), set())
    if word in {"no", "number"}:
        stems |= {"no", "number"}
    many_documents = len({filename for _, filename, _ in vocab.labels}) > 1
    options, seen = [], set()
    for label, filename, _category in vocab.labels:
        label_stems = {qp.stem(t) for t in qp.tokenize(label)}
        if not label_stems & stems or label.lower() in seen:
            continue
        seen.add(label.lower())
        options.append(f"What is the {label} in {filename}?" if many_documents and filename else _ask(label))
        if len(options) >= limit:
            break
    return options


def _topic_options(terms: set[str], vocab: Vocabulary, limit: int = 5) -> list[str]:
    """For a bare topic ("car insurance"): the fields of the document(s) it names best —
    car_insurance.pdf over a health policy that only shares "insurance"."""
    def overlap(filename: str, category: str) -> int:
        return len(terms & {qp.stem(t) for t in qp.tokenize(f"{filename} {category}".replace("_", " "))})

    best = max((overlap(f, c) for _, f, c in vocab.labels), default=0)
    options, seen = [], set()
    for label, filename, category in vocab.labels:
        if not best or overlap(filename, category) < best or label.lower() in seen:
            continue
        seen.add(label.lower())
        options.append(_ask(label))
        if len(options) >= limit:
            break
    return options


def _examples(vocab: Vocabulary, limit: int = 3) -> list[str]:
    preferred = ("number", "date", "name", "amount", "premium", "total", "expiry")
    labels = sorted({label for label, _, _ in vocab.labels},
                    key=lambda l: (not any(p in l.lower() for p in preferred), len(l)))
    return [_ask(label) for label in labels[:limit]] or ["What is the policy number?", "When does it expire?"]


_QUESTION_WORDS = re.compile(
    r"\b(what|when|where|which|who|whom|whose|how|why|is|are|was|were|do|does|did|can|could|"
    r"will|would|should|tell|show|give|list|find|summari[sz]e|explain|describe|get)\b", re.IGNORECASE)


def understand(text: str, vocab: Vocabulary, indian: bool = False) -> Understanding:
    if indian:
        # Indian-language questions are matched by IndicBERT sub-words and translation;
        # nothing here is fuzzed (no word list to check a correction against).
        return Understanding(text)
    repaired, corrections = repair_typos(text, vocab)
    result = Understanding(repaired, corrections=corrections)
    if (qp.wants_summary(repaired) or qp.mentions_documents(repaired) or qp.wants_plan(repaired)
            or qp.wants_calculation(repaired)):
        return result      # "give me an overview", "what is this document about?", "make a timetable"
    if qp.wants_plan(text) or qp.wants_calculation(text):
        return Understanding(text)   # a plan / sum request a "correction" would have hidden
    terms = [t for t in qp.tokenize(repaired) if t not in qp.STOPWORDS]
    words = [t for t in terms if t.isalpha()]
    if not terms:
        result.kind, result.options = "empty", _examples(vocab)
        return result
    common = _common()
    # Gibberish only when there is a real-word list to tell it apart from a rare word.
    if (common and words and len(words) == len(terms)
            and not any(_recognised(w, vocab, common) for w in words)
            and all(_looks_random(w) for w in words)):
        result.kind, result.options = "gibberish", _examples(vocab)
        return result
    stems = {qp.stem(t) for t in terms}
    if stems <= {qp.stem(g) for g in _GENERIC} and len(stems) == 1 and not qp.wants_summary(repaired):
        word = terms[0]
        options = _label_options(word, vocab)
        if len(options) >= 2:
            result.kind, result.options, result.subject = "vague", options, word
            return result
    if not _QUESTION_WORDS.search(repaired) and not qp.wants_summary(repaired):
        topic = _topic_options(stems, vocab)
        named = {qp.stem(t) for label, filename, category in vocab.labels for t in qp.tokenize(label)}
        if topic and not stems & named and len(stems) <= 3:
            result.kind, result.options, result.subject = "topic", topic, " ".join(terms)
            return result
    return result


def clarification(understanding: Understanding) -> str:
    """What to say instead of guessing (the options are offered as buttons too)."""
    options = understanding.options
    listed = "\n".join(f"- {o}" for o in options)
    if understanding.kind == "vague":
        return f"Which {understanding.subject} do you mean? For example:\n{listed}"
    if understanding.kind == "topic":
        return f"What would you like to know about {understanding.subject}? For example:\n{listed}"
    if understanding.kind == "gibberish":
        return f"Sorry, I didn't understand that. Could you rephrase your question? For example:\n{listed}"
    return f"Could you tell me a bit more about what you're looking for? For example:\n{listed}"
