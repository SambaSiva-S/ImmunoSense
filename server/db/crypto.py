"""Encrypts people's own words before they are written to the database.

Turned on by IMMUNOSENSE_PHI_KEY (any random text of 32 characters or more). With
it, someone who gets a copy of the database, or its password, sees scrambled text.
Losing the key means losing the text, so keep a copy in a password manager.

Changing the key: put the old one in IMMUNOSENSE_PHI_KEY_OLD and the new one in
IMMUNOSENSE_PHI_KEY. New text uses the new key; old text can still be read.

Text saved before encryption was turned on stays readable, and is encrypted the
next time it is saved.
"""

from __future__ import annotations

import base64
import hashlib
import os
from functools import lru_cache

from cryptography.fernet import Fernet, InvalidToken, MultiFernet

PREFIX = "enc:v1:"
MIN_KEY_LENGTH = 32


class EncryptionError(RuntimeError):
    """Never contains the text or the key."""


@lru_cache(maxsize=4)
def _cipher(key: str, old: str) -> MultiFernet:
    for k in filter(None, (key, old)):
        if len(k) < MIN_KEY_LENGTH:
            raise EncryptionError(f"The encryption key must have at least {MIN_KEY_LENGTH} characters.")
    # The key is long and random, so one hash is enough to get the 32 bytes Fernet needs.
    return MultiFernet([Fernet(base64.urlsafe_b64encode(hashlib.sha256(b"immunosense-text-v1:" + k.encode()).digest()))
                        for k in (key, old) if k])


def _current() -> MultiFernet | None:
    key = os.environ.get("IMMUNOSENSE_PHI_KEY", "").strip()
    return _cipher(key, os.environ.get("IMMUNOSENSE_PHI_KEY_OLD", "").strip()) if key else None


def is_on() -> bool:
    """True when new text is encrypted. Raises if the key is too short to use."""
    return _current() is not None


def encrypt(text: str) -> str:
    cipher = _current()
    return PREFIX + cipher.encrypt(text.encode()).decode() if cipher else text


def decrypt(stored: str) -> str:
    if not stored.startswith(PREFIX):
        return stored  # saved before encryption was turned on
    cipher = _current()
    if cipher is None:
        raise EncryptionError("This text is encrypted, but IMMUNOSENSE_PHI_KEY is not set.")
    try:
        return cipher.decrypt(stored[len(PREFIX):].encode()).decode()
    except InvalidToken:
        raise EncryptionError("This text was encrypted with a different key.") from None
