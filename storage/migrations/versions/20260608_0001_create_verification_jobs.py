from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "20260608_0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "api_keys",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("key_hash", sa.String(length=128), nullable=False),
        sa.Column("name", sa.String(length=128), nullable=True),
        sa.Column("owner_email", sa.String(length=254), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False),
    )
    op.create_index("ix_api_keys_key_hash", "api_keys", ["key_hash"], unique=True)

    op.create_table(
        "verification_jobs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "api_key_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("api_keys.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("processing_ms", sa.Float(), nullable=True),
        sa.Column("options", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("api_key_hash", sa.String(length=64), nullable=True),
        sa.Column("user_id", sa.String(length=128), nullable=True),
    )
    op.create_index("ix_verification_jobs_status", "verification_jobs", ["status"])
    op.create_index("ix_verification_jobs_api_key_id", "verification_jobs", ["api_key_id"])
    op.create_index("ix_verification_jobs_created_at", "verification_jobs", ["created_at"])
    op.create_index("ix_verification_jobs_api_key_hash", "verification_jobs", ["api_key_hash"])
    op.create_index("ix_verification_jobs_user_id", "verification_jobs", ["user_id"])

    op.create_table(
        "verification_results",
        sa.Column(
            "job_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("verification_jobs.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("faithfulness_score", sa.Float(), nullable=False),
        sa.Column("verdict", sa.String(length=32), nullable=False),
        sa.Column("claims", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("model_used", sa.String(length=128), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "claims",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "job_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("verification_jobs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("text", sa.String(), nullable=False),
        sa.Column("label", sa.String(length=32), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("evidence", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("hallucinated_span", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
    )
    op.create_index("ix_claims_job_id", "claims", ["job_id"])


def downgrade() -> None:
    op.drop_index("ix_claims_job_id", table_name="claims")
    op.drop_table("claims")
    op.drop_table("verification_results")
    op.drop_index("ix_verification_jobs_user_id", table_name="verification_jobs")
    op.drop_index("ix_verification_jobs_api_key_hash", table_name="verification_jobs")
    op.drop_index("ix_verification_jobs_created_at", table_name="verification_jobs")
    op.drop_index("ix_verification_jobs_api_key_id", table_name="verification_jobs")
    op.drop_index("ix_verification_jobs_status", table_name="verification_jobs")
    op.drop_table("verification_jobs")
    op.drop_index("ix_api_keys_key_hash", table_name="api_keys")
    op.drop_table("api_keys")
