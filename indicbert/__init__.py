"""IndicBERT — local multilingual layer for Indian languages. See README.md."""

from indicbert.scripts import detect_languages, has_indic_script
from indicbert.service import get_indicbert, is_downloaded, subword_pieces

__all__ = ["detect_languages", "get_indicbert", "has_indic_script", "is_downloaded",
           "subword_pieces"]
