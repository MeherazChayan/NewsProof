"""Versioned claim reports and one binary vote per participant."""
from alembic import op
import sqlalchemy as sa

revision = "20261222_0015"
down_revision = "20260420_0014"


def upgrade():
    if op.get_bind().dialect.name == "postgresql":
        op.execute("ALTER TYPE jobstatus ADD VALUE IF NOT EXISTS 'Processed'")
    op.add_column("verification_jobs", sa.Column("parent_id", sa.Uuid(), sa.ForeignKey("verification_jobs.id")))
    op.create_table("claim_feedback",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("job_id", sa.Uuid(), sa.ForeignKey("verification_jobs.id"), nullable=False),
        sa.Column("claim_index", sa.Integer, nullable=False),
        sa.Column("participant", sa.String(64), nullable=False),
        sa.Column("vote", sa.Boolean),
        sa.Column("comment", sa.Text),
        sa.Column("source", sa.Text),
        sa.UniqueConstraint("job_id", "claim_index", "participant", name="uq_claim_participant"))


def downgrade():
    op.drop_table("claim_feedback")
    op.drop_column("verification_jobs", "parent_id")
