"""Configuration: config.yaml for settings, environment/.env for secrets."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from dotenv import load_dotenv


@dataclass(frozen=True)
class Asset:
    exchange: str
    ticker: str
    name: str
    code: str
    aliases: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    search: tuple[str, ...] = ()

    def mentioned_in(self, text: str) -> bool:
        """True if text names the asset by alias, padded code or cashtag.

        A bare number such as "700" is ignored: it is far more often a price or amount.
        """
        for term in self.exclude:
            text = text.replace(term, " ")
        code = re.escape(self.code.lstrip("0"))
        if re.search(rf"[$#]0*{code}(?!\d)|(?<!\d)0*{code}\.(?:HK|KS)\b", text, re.I):
            return True
        width = 6 if self.exchange == "KRX" else 5
        padded = {self.code.zfill(width), self.code.zfill(4)} if self.exchange == "HKEX" else {self.code}
        padded = {p for p in padded if p.startswith("0")}
        if padded and re.search(rf"(?<!\d)(?:{'|'.join(padded)})(?!\d)", text):
            return True
        for alias in self.aliases:
            pattern = rf"\b{re.escape(alias)}\b" if alias.isascii() else re.escape(alias)
            if re.search(pattern, text, re.I):
                return True
        return False


@dataclass
class Config:
    raw: dict
    root: Path
    assets: list[Asset] = field(default_factory=list)

    def __getitem__(self, key):
        return self.raw[key]

    def exchange(self, name: str) -> dict:
        return self.raw["exchanges"][name]

    def by_exchange(self, name: str) -> list[Asset]:
        return [a for a in self.assets if a.exchange == name]


def load(path: str | Path = "config.yaml") -> Config:
    path = Path(path).resolve()
    load_dotenv(path.parent / ".env")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assets = [
        Asset(ex, a["ticker"], a["name"], str(a["code"]), tuple(a.get("aliases", ())),
              tuple(a.get("exclude", ())), tuple(a.get("search", ())))
        for ex, spec in raw["exchanges"].items()
        for a in spec["assets"]
    ]
    return Config(raw, path.parent, assets)


def secret(name: str, required: bool = True) -> str | None:
    value = (os.getenv(name) or "").strip()
    if required and not value:
        raise SystemExit(f"{name} is not set. Copy .env.example to .env and fill it in.")
    return value or None
