"""Compatibility import path for span localization."""

from core.span_localizer import (
    SpanLocalizer,
    highlight_hallucinated_spans,
    print_highlighted_hallucinations,
)

__all__ = [
    "SpanLocalizer",
    "highlight_hallucinated_spans",
    "print_highlighted_hallucinations",
]
