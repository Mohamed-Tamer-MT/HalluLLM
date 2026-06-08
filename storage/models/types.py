from __future__ import annotations

from typing import Any
from uuid import UUID

from sqlalchemy import CHAR, JSON
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.types import TypeDecorator


class GUID(TypeDecorator[UUID]):
    """Platform-independent UUID type.

    PostgreSQL stores native UUID values; SQLite stores canonical strings so the
    async unit tests can use the same ORM models.
    """

    impl = CHAR
    cache_ok = True

    def load_dialect_impl(self, dialect: Any) -> Any:
        if dialect.name == "postgresql":
            return dialect.type_descriptor(PG_UUID(as_uuid=True))
        return dialect.type_descriptor(CHAR(36))

    def process_bind_param(self, value: UUID | str | None, dialect: Any) -> UUID | str | None:
        if value is None:
            return None
        resolved = value if isinstance(value, UUID) else UUID(str(value))
        if dialect.name == "postgresql":
            return resolved
        return str(resolved)

    def process_result_value(self, value: UUID | str | None, dialect: Any) -> UUID | None:
        del dialect
        if value is None:
            return None
        return value if isinstance(value, UUID) else UUID(str(value))


jsonb_type = JSONB().with_variant(JSON(), "sqlite")


__all__ = ["GUID", "jsonb_type"]
