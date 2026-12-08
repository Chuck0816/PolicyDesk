"""Shared evidence and validation for California real estate."""

from datetime import date
from typing import Annotated, Literal
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]
Version = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")]
Excerpt = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]


class StrictRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


def public_url(value: str) -> str:
    """Keep source links safe to render and remove stale page fragments."""
    if not value:
        return ""
    parts = urlsplit(value)
    if (
        parts.scheme != "https"
        or not parts.hostname
        or parts.username
        or parts.password
        or any(char.isspace() or char in '<>()"' for char in value)
    ):
        raise ValueError("A source URL must be an HTTPS link without credentials.")
    return urlunsplit(parts._replace(fragment=""))


class Source(StrictRecord):
    title: Label
    url: str = Field(default="", max_length=2048)
    page: int | None = Field(default=None, ge=1, strict=True)
    section: Label | None = None
    version: Version
    as_of: date | None = None

    @field_validator("url")
    @classmethod
    def validate_url(cls, value):
        return public_url(value)

    @property
    def location(self):
        locator = f"p. {self.page}" if self.page else self.section
        date_label = f", {self.as_of}" if self.as_of else ""
        return f"{self.title}, {locator}, v{self.version}{date_label}"

    @property
    def link(self):
        return f"{self.url}#page={self.page}" if self.url and self.page else self.url


class Evidence(StrictRecord):
    source: Source
    text: str
    kind: str


class Claim(StrictRecord):
    text: Excerpt
    evidence_ids: list[Annotated[int, Field(strict=True, ge=1)]] = Field(min_length=1, max_length=4)


class CitedAnswer(StrictRecord):
    claims: list[Claim] = Field(max_length=8)


class Intent(StrictRecord):
    funding_source: Literal["business_loan", "other", "unclear"]
    purpose: Literal["down_payment", "other", "unclear"]
    requested_action: Literal["use_funds", "conceal_funds", "information", "unrelated", "unclear"]
    signals: list[str] = Field(max_length=5)
