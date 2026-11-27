"""Tests for pricing vectors before any call, and for reading the OpenRouter balance."""

from __future__ import annotations

import httpx
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from search.config import load_settings
from search.index.price import count_billed, openrouter_balance, package_candidate


class TestPrice:
    def test_the_api_bills_one_token_more_per_text(self):
        tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "a": 1, "b": 2}, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()

        billed = count_billed(["a b", "a"], tokenizer)

        assert (billed.texts, billed.tokens, billed.billed) == (2, 3, 5)
        assert billed.cost_usd(1_000_000.0) == 5.0

    def test_the_service_runs_the_vectors_of_its_package(self, tmp_path):
        settings = load_settings(data_root=tmp_path)

        assert settings.service.package.endswith(package_candidate(settings).name)


class TestBalance:
    def test_the_balance_is_what_was_bought_less_what_was_used(self):
        def handler(request):
            assert request.headers["authorization"] == "Bearer sk-or-test"
            return httpx.Response(200, json={"data": {"total_credits": 10.0, "total_usage": 2.5}})

        balance = openrouter_balance("sk-or-test", transport=httpx.MockTransport(handler))

        assert balance.left_usd == 7.5

    def test_a_refusal_names_the_status_and_never_the_key(self):
        transport = httpx.MockTransport(lambda request: httpx.Response(401, text="no"))

        with pytest.raises(RuntimeError, match="401") as raised:
            openrouter_balance("sk-or-secret", transport=transport)
        assert "sk-or-secret" not in str(raised.value)

    def test_an_answer_without_a_balance_stops(self):
        transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"data": {}}))

        with pytest.raises(RuntimeError, match="no balance"):
            openrouter_balance("sk-or-test", transport=transport)
