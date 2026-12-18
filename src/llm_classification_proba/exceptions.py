"""Exception hierarchy of the package.

Every error raised on purpose by the package derives from :class:`LLMClassificationError`, so
callers can catch a single type while still being able to distinguish the failure modes.
"""

from __future__ import annotations


class LLMClassificationError(Exception):
    """Base class for all errors raised by ``llm_classification_proba``."""


class LabelSetError(LLMClassificationError, ValueError):
    """The set of labels is invalid (duplicates, non-slug names, unknown label...)."""


class LabelParseError(LLMClassificationError):
    """The model answer could not be parsed into one of the allowed labels."""


class MissingLogprobsError(LLMClassificationError):
    """The server did not return the token logprobs needed to compute a probability."""


class TokenAlignmentError(LLMClassificationError):
    """The returned tokens cannot be aligned with the returned message content.

    The computation relies on the assumption that the concatenation of the token byte strings
    equals the UTF-8 encoded message content. If a server breaks this assumption (e.g. it strips
    leading spaces when detokenizing single tokens), we fail loudly instead of guessing.
    """


class LLMRequestError(LLMClassificationError):
    """The request to the LLM server failed (after retries, if the error was retryable)."""


class UnsupportedServerFeatureError(LLMClassificationError):
    """The server does not support a feature required by the selected strategy."""
