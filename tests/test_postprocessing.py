"""Tests for parsing RAG responses."""

import json

import pytest

from classifai.exceptions import HookError
from classifai.indexers.dataclasses import VectorStoreSearchOutput
from classifai.indexers.hooks.default_hooks.postprocessing import RagHook


@pytest.fixture
def search_subset():
    return VectorStoreSearchOutput(
        {
            "query_id": ["query-1"],
            "query_text": ["query"],
            "doc_label": ["label"],
            "doc_text": ["document"],
            "rank": [0],
            "score": [0.9],
        }
    )


@pytest.mark.parametrize(
    ("response", "message"),
    [
        ("{}", "LLM response could not be parsed from JSON as a list"),
        ("[]", "LLM response length does not match search output length"),
    ],
)
def test_rag_parser_preserves_validation_error(search_subset, response, message):
    with pytest.raises(HookError) as exc_info:
        RagHook._default_parse_LLM_response(search_subset, response)

    assert exc_info.value.message == message
    assert exc_info.value.context == {"postprocessing": "RAGHook"}


def test_rag_parser_chains_invalid_json_error(search_subset):
    with pytest.raises(HookError, match="could not be parsed as valid JSON") as exc_info:
        RagHook._default_parse_LLM_response(search_subset, "not JSON")

    assert isinstance(exc_info.value.__cause__, json.JSONDecodeError)


def test_rag_parser_returns_valid_response(search_subset):
    assert RagHook._default_parse_LLM_response(search_subset, '["answer"]') == ["answer"]
