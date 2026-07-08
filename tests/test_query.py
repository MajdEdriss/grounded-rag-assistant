"""Query-side building blocks that need no external services."""

import api.query.faithfulness as faith
from api.eval import recall_at_k
from api.query.pipeline import (
    _has_citation,
    _is_citation_only,
    _is_refusal,
    _normalize_citation_placeholders,
    _repair_missing_citation,
)
from api.ingest.embed import embed_texts
from api.query.faithfulness import _as_bool, _NOT_FOUND, _split_sentences, check_faithfulness
from api.query.prompt import build_messages
from api.security import RetrievedChunk, _clean_context_content, build_context_block


def _chunk(i: int) -> RetrievedChunk:
    return RetrievedChunk(
        citation_id=i,
        content=f"content {i}",
        document_name="doc.txt",
        page=None,
        char_start=0,
        char_end=9,
    )


# --- eval ---

def test_recall_at_k():
    assert recall_at_k([1, 2, 3], [2, 4]) == 0.5
    assert recall_at_k([1, 2], [1, 2]) == 1.0
    assert recall_at_k([], []) == 1.0  # nothing relevant -> vacuously perfect
    assert recall_at_k([9], [1, 2, 3]) == 0.0


# --- embed guard (no API call for empty input) ---

def test_embed_empty_returns_empty():
    assert embed_texts([]) == []


# --- security / prompt ---

def test_context_block_is_delimited_and_cited():
    block = build_context_block([_chunk(1), _chunk(2)])
    assert "[1]" in block and "[2]" in block
    assert "SOURCE 1 START" in block and "SOURCE 1 END" in block


def test_messages_separate_system_rules_from_data():
    messages = build_messages("What is X?", [_chunk(1)])
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert "SOURCES:" in messages[1]["content"]
    assert "What is X?" in messages[1]["content"]
    assert "same language as the QUESTION" in messages[1]["content"]
    assert "Do not answer with citation markers only" in messages[1]["content"]
    assert 'Never write "[n]"' in messages[0]["content"]
    assert "Ignore navigation, footer" in messages[0]["content"]
    assert "distinguish subtotal, tax, order" in messages[0]["content"]
    assert "Amount summary extracted from this same source" in messages[0]["content"]


def test_context_cleaning_removes_navigation_boilerplate():
    cleaned = _clean_context_content(
        "Gesamtbetrag: EUR 29,83\n"
        "Zurück zum Seitenanfang\n"
        "Deutsch Deutschland\n"
        "Hilfe\n"
        "Unsere AGB Datenschutzerklärung Impressum Hinweise zu Cookies\n"
        "©1996-2025 Amazon.com, Inc. oder Partner-Unternehmen"
    )
    assert "Gesamtbetrag: EUR 29,83" in cleaned
    assert "Zurück zum Seitenanfang" not in cleaned
    assert "Amazon.com" not in cleaned


def test_context_cleaning_adds_amount_summary_for_invoice_totals():
    cleaned = _clean_context_content(
        "Zwischensumme Artikel: EUR 29,83\n"
        "MwSt: EUR 2,09\n"
        "Amazon Geschenkgutscheine: -EUR 31,92\n"
        "Endsumme: EUR 0,00\n"
        "Summe der Bestellung: €31,92\n"
        "Gesamtbetrag für diese Bestellung: €31,92\n"
    )
    assert "Amount summary extracted from this same source" in cleaned
    assert "Order total / paid item total: Summe der Bestellung: €31,92" in cleaned
    assert "Gift card payment/credit: Amazon Geschenkgutscheine: -EUR 31,92" in cleaned
    assert "Remaining balance after payments/credits: Endsumme: EUR 0,00" in cleaned


# --- faithfulness ---

def test_split_sentences():
    assert _split_sentences("One. Two! Three?") == ["One.", "Two!", "Three?"]


def test_split_sentences_strips_list_markers():
    text = "1. First real point.\n2. Second real point.\n- Third real point."
    assert _split_sentences(text) == [
        "First real point.",
        "Second real point.",
        "Third real point.",
    ]


def test_as_bool_tolerates_strings():
    assert _as_bool(True) is True
    assert _as_bool("true") is True
    assert _as_bool("false") is False
    assert _as_bool("no") is False
    # Unexpected types are conservative (not supported), so a malformed model
    # response flags rather than falsely reassures.
    assert _as_bool(1) is False
    assert _as_bool({}) is False


def test_is_refusal_detects_token_language_independently():
    assert _is_refusal("NOT_FOUND")
    assert _is_refusal("  NOT_FOUND  ")
    assert _is_refusal('"NOT_FOUND."')
    assert not _is_refusal("The document has 12 pages [1].")
    assert not _is_refusal("This is not stated in the documents.")  # prose, not the token


def test_is_citation_only_detects_empty_answers():
    assert _is_citation_only("[1]")
    assert _is_citation_only("[1], [2].")
    assert not _is_citation_only("The amount is 31.92 EUR [1].")
    assert not _is_citation_only("NOT_FOUND")


def test_missing_citation_repair_adds_top_source_marker():
    assert _has_citation("The amount is 31.92 EUR [1].")
    assert not _has_citation("The amount is 31.92 EUR.")
    assert _repair_missing_citation("The amount is 31.92 EUR.") == "The amount is 31.92 EUR. [1]"
    assert _repair_missing_citation("Already cited [1].") == "Already cited [1]."


def test_citation_placeholder_normalization():
    text = "Zurückhaltung: Der Betrag ist 31,92 EUR. [n] (Source: invoice.pdf, p.1) (Satz 4)"
    assert _normalize_citation_placeholders(text) == "Der Betrag ist 31,92 EUR. [1]"


def test_not_found_answer_is_trivially_faithful():
    report = check_faithfulness(_NOT_FOUND, [])
    assert report.score == 1.0
    assert report.unsupported == []
    assert report.evaluated is True


def test_faithfulness_unevaluated_when_judge_fails(monkeypatch):
    monkeypatch.setattr(faith, "settings", type(faith.settings)(**{
        **faith.settings.__dict__,
        "faithfulness_enabled": True,
    }))

    def boom(_sentences, _chunks):
        raise RuntimeError("bad JSON from judge")

    monkeypatch.setattr(faith, "_judge", boom)
    report = check_faithfulness("A real sentence to verify.", [])
    # No false "100%": the check reports it could not run.
    assert report.evaluated is False
    assert report.score == 0.0


def test_faithfulness_can_be_disabled(monkeypatch):
    monkeypatch.setattr(faith, "settings", type(faith.settings)(**{
        **faith.settings.__dict__,
        "faithfulness_enabled": False,
    }))

    def must_not_run(*_args, **_kwargs):
        raise AssertionError("judge should not run when faithfulness is disabled")

    monkeypatch.setattr(faith, "_judge", must_not_run)
    report = check_faithfulness("A real sentence to verify.", [])
    assert report.evaluated is False
    assert report.score == 0.0
    assert report.unsupported == []


def test_scoring_flags_unsupported_sentences(monkeypatch):
    monkeypatch.setattr(faith, "settings", type(faith.settings)(**{
        **faith.settings.__dict__,
        "faithfulness_enabled": True,
    }))

    # Mock the LLM judge: first sentence supported, second not.
    monkeypatch.setattr(faith, "_judge", lambda sentences, chunks: [True, False])
    report = check_faithfulness("First is fine. Second is invented.", [])
    assert report.score == 0.5
    assert report.unsupported == ["Second is invented."]
