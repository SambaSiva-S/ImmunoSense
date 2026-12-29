"""Checks that the database is ready for encrypted text."""

from sqlalchemy import inspect

from server.db.base import Base
from server.db.types import EncryptedString


def check_room_for_encrypted_text(engine) -> None:
    """Refuse to start if encrypted text would not fit, instead of failing on every save."""
    if engine.dialect.name != "postgresql":
        return
    db = inspect(engine)
    short = []
    for table in Base.metadata.tables.values():
        names = {c.name for c in table.columns if isinstance(c.type, EncryptedString)}
        if names:
            short += [f"{table.name}.{c['name']}" for c in db.get_columns(table.name, schema=table.schema)
                      if c["name"] in names and getattr(c["type"], "length", None)]
    if short:
        raise RuntimeError("Encryption is on, but the database is not ready. Run \"Update database\" on GitHub "
                           "first. Too short: " + ", ".join(sorted(short)))
