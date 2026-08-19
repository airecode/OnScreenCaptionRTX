"""The languages On Screen Caption offers, in one place.

Gemma 4 is prompted in English, and a prompt reads better with a language *name*
than with a code: "the speech is in Japanese" steers it, "the speech is in ja"
mostly does not. But codes are what people type on a command line and what the
old config files hold, so both are accepted everywhere and normalised here.

Anything not in this table is passed through untouched - the model knows far
more languages than are worth putting in a dropdown, so "Swiss German" or
"Egyptian Arabic" in config.toml works exactly as written.
"""

from __future__ import annotations

#: (ISO 639-1 code, English name). Order is what the GUI shows.
LANGUAGES: tuple[tuple[str, str], ...] = (
    ("en", "English"),
    ("zh", "Chinese (Simplified)"),
    ("zh-Hant", "Chinese (Traditional)"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("de", "German"),
    ("it", "Italian"),
    ("pt", "Portuguese"),
    ("ru", "Russian"),
    ("ar", "Arabic"),
    ("hi", "Hindi"),
    ("id", "Indonesian"),
    ("ms", "Malay"),
    ("th", "Thai"),
    ("vi", "Vietnamese"),
    ("nl", "Dutch"),
    ("pl", "Polish"),
    ("tr", "Turkish"),
    ("uk", "Ukrainian"),
)

_BY_CODE = {code.lower(): name for code, name in LANGUAGES}
_BY_NAME = {name.lower(): name for _, name in LANGUAGES}


def name_for(value: str) -> str:
    """Normalise whatever was configured into something to put in a prompt.

    "ja" -> "Japanese", "japanese" -> "Japanese", "" -> "", and anything
    unrecognised comes back as it was given.
    """
    text = (value or "").strip()
    if not text:
        return ""
    return _BY_CODE.get(text.lower()) or _BY_NAME.get(text.lower()) or text


def code_for(value: str) -> str:
    """The inverse, for writing a tidy config.toml. Falls back to the input."""
    text = (value or "").strip()
    if not text:
        return ""
    if text.lower() in _BY_CODE:
        return text
    for code, name in LANGUAGES:
        if name.lower() == text.lower():
            return code
    return text
