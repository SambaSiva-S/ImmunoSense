"""Dialect-aware column types and the PHI-encryption seam.

Two concerns:

1. PORTABLE TYPES — production runs on Postgres (JSONB, native UUID), but tests
   run on SQLite. SQLAlchemy's TypeDecorator + with_variant lets one model
   definition use the right native type per engine. We define JSONType and
   GUID so the models read cleanly and work on both.

2. ENCRYPTED TEXT — EncryptedString scrambles people's own words before they
   reach the database, when IMMUNOSENSE_PHI_KEY is set (server/db/crypto.py).
"""

from __future__ import annotations

import uuid

from sqlalchemy import CHAR, Text, TypeDecorator
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.types import JSON

from server.db import crypto


class GUID(TypeDecorator):
    """Platform-independent UUID: native UUID on Postgres, CHAR(36) on others."""

    impl = CHAR
    cache_ok = True

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql":
            return dialect.type_descriptor(UUID(as_uuid=True))
        return dialect.type_descriptor(CHAR(36))

    def process_bind_param(self, value, dialect):
        if value is None:
            return value
        if dialect.name == "postgresql":
            return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))
        return str(value)

    def process_result_value(self, value, dialect):
        if value is None:
            return value
        return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))


# JSONB on Postgres, generic JSON on SQLite/others.
JSONType = JSON().with_variant(JSONB(), "postgresql")


class EncryptedString(TypeDecorator):
    """A column holding someone's own words. Encrypted when IMMUNOSENSE_PHI_KEY is set.

    See server/db/crypto.py. The same text looks different each time it is saved,
    so these columns can't be searched, sorted or made unique in SQL.
    """

    impl = Text
    cache_ok = True

    # Marker attribute so tooling can find these columns: `col.type.is_phi`.
    is_phi = True

    def process_bind_param(self, value, dialect):
        return None if value is None else crypto.encrypt(str(value))

    def process_result_value(self, value, dialect):
        return None if value is None else crypto.decrypt(value)
