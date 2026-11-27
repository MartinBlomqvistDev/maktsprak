"""What vectors cost before any call is made, and what the OpenRouter key has left.

The service's vectors come from the candidate whose name ends the package's
name, through OpenRouter, at a listed price per million input tokens. The run
that embedded the corpus was billed about one token per text more than the
model's own tokenizer counts, so the tokenizer's count plus one per text prices
a set of texts without sending them anywhere. The balance comes from
OpenRouter's account of the key's credits, which costs nothing. The key is
never printed, and no message here holds it.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import httpx
from pydantic import BaseModel, ConfigDict
from tokenizers import Tokenizer

from search.config import CandidateSettings, Settings
from search.corpus.tokens import token_lengths

#: Where the candidates' tokenizers are kept, under the search-data directory.
TOKENIZERS = Path("candidate_check") / "tokenizers"
#: The repository on Hugging Face of the tokenizer of the service's model.
TOKENIZER_REPO = "Qwen/Qwen3-Embedding-8B"
#: How many tokens more than the tokenizer counts the API billed for each text.
BILLED_TOKENS_PER_TEXT = 1
#: OpenRouter's account of the credits bought with a key and what they paid for.
CREDITS_URL = "https://openrouter.ai/api/v1/credits"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class BilledTokens(_Frozen):
    """The tokens of a set of texts, as the tokenizer counts them and as the API bills them.

    Attributes:
        texts: How many texts.
        tokens: Their tokens, counted by the model's tokenizer.
        billed: The tokens the API would bill: one more per text.
    """

    texts: int
    tokens: int
    billed: int

    def cost_usd(self, price_per_million_usd: float) -> float:
        """Price the billed tokens, rounded to a hundredth of a cent."""
        return round(self.billed * price_per_million_usd / 1e6, 4)


class Balance(_Frozen):
    """What the key's account holds, in US dollars.

    Attributes:
        credits_usd: Every credit bought.
        used_usd: What the credits have paid for so far.
    """

    credits_usd: float
    used_usd: float

    @property
    def left_usd(self) -> float:
        """What is left to spend."""
        return round(self.credits_usd - self.used_usd, 4)


def package_candidate(settings: Settings) -> CandidateSettings:
    """Return the candidate whose vectors the service's package holds.

    Raises:
        ValueError: If no candidate's name ends the package's name.
    """
    package = settings.service.package
    for candidate in settings.vectors.candidates:
        if package.endswith(candidate.name):
            return candidate
    raise ValueError(f"No candidate's name ends the name of the package {package}.")


def load_tokenizer(search_dir: Path, candidate: CandidateSettings) -> Tokenizer:
    """Load the tokenizer of *candidate* at its revision, set to count every token.

    Args:
        search_dir: The search-data directory, which holds the tokenizers.
        candidate: The model whose tokenizer to load.

    Returns:
        The tokenizer, with truncation and padding switched off.
    """
    path = search_dir / TOKENIZERS / TOKENIZER_REPO / candidate.revision / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def count_billed(texts: Iterable[str], tokenizer: Tokenizer) -> BilledTokens:
    """Count the tokens of *texts* and the tokens the API would bill for them."""
    count = 0
    tokens = 0
    for length in token_lengths(texts, tokenizer):
        count += 1
        tokens += length
    return BilledTokens(texts=count, tokens=tokens, billed=tokens + BILLED_TOKENS_PER_TEXT * count)


def openrouter_balance(
    key: str,
    *,
    transport: httpx.BaseTransport | None = None,
    url: str = CREDITS_URL,
) -> Balance:
    """Ask OpenRouter what the key's account holds. The request costs nothing.

    Args:
        key: The OpenRouter key.
        transport: A transport for tests; the network by default.
        url: The address of the account.

    Returns:
        The credits bought and what they have paid for.

    Raises:
        RuntimeError: If OpenRouter answers other than 200 with both figures.
            The message gives the status only.
    """
    with httpx.Client(transport=transport, timeout=30.0) as client:
        response = client.get(url, headers={"Authorization": f"Bearer {key}"})
    if response.status_code != httpx.codes.OK:
        raise RuntimeError(
            f"OpenRouter answered {response.status_code} when asked for the balance."
        )
    try:
        data = response.json()["data"]
        return Balance(
            credits_usd=float(data["total_credits"]), used_usd=float(data["total_usage"])
        )
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError("OpenRouter's answer holds no balance.") from error
