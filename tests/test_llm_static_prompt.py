"""
The chat model keeps its state after the system prompt between questions
(ctranslate2 static_prompt, modules/llm._split_system_turn) — only safe if the split
is EXACT: the system turn's tokens followed by the rest must be the very tokens of the
whole prompt, or the model would read a different prompt. Checked with the real
tokenizer when it is on this machine.
"""

from __future__ import annotations

import pytest

from modules import llm, rag


@pytest.fixture(scope="module")
def tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(llm.tokenizer_source(), local_files_only=True)
    except Exception:
        pytest.skip("the chat model's tokenizer is not downloaded")


@pytest.mark.parametrize("system_prompt", [rag.SYSTEM_PROMPT, rag.GENERAL_SYSTEM_PROMPT, rag.SUMMARY_SYSTEM_PROMPT])
@pytest.mark.parametrize("user_prompt", [
    "USER QUESTION:\nWhat is my policy number?\n\nDOCUMENT CONTEXT:\nPolicy Number: HSP-2024-88213\n\nANSWER:",
    "भारताच्या उत्तरेला कोणता पर्वत आहे?",
    "x",
])
def test_the_split_is_exact(tokenizer, system_prompt, user_prompt):
    tokens = llm._chat_prompt_tokens(tokenizer, system_prompt, user_prompt)
    split = llm._split_system_turn(tokenizer, system_prompt, tokens)
    assert split is not None
    static, rest = split
    assert static + rest == tokens
    assert len(static) > 50 and rest  # the system turn is cached; the question is not


def test_a_prompt_that_does_not_start_with_the_system_turn_is_not_split(tokenizer):
    tokens = llm._chat_prompt_tokens(tokenizer, "One system prompt.", "question")
    assert llm._split_system_turn(tokenizer, "A different system prompt.", tokens) is None
