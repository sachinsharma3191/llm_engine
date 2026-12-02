"""Versioned benchmark reports: JSON for machines, Markdown for people, and schema checks."""

from .report import (
    SCHEMA_VERSION,
    build_report,
    to_markdown,
    validate_report,
    write_report,
)

__all__ = [
    "SCHEMA_VERSION",
    "build_report",
    "to_markdown",
    "validate_report",
    "write_report",
]
