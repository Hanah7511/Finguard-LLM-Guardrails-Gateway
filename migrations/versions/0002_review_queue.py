"""Add the review queue: requests held for a person, and each person's decision."""
from alembic import op

revision = "0002"
down_revision = "0001"


def upgrade() -> None:
    # One row per held request. Personal data in the text is already replaced by tokens.
    op.execute("""
        CREATE TABLE review_items (
            item_id        TEXT        PRIMARY KEY,
            event          TEXT        NOT NULL,
            case_id        TEXT,
            layer          TEXT        NOT NULL,
            reason         TEXT        NOT NULL,
            priority       TEXT        NOT NULL CHECK (priority IN ('CRITICAL', 'HIGH', 'MEDIUM', 'LOW')),
            priority_rank  SMALLINT    NOT NULL,
            masked_text    TEXT,
            held_at        TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """)
    op.execute("CREATE INDEX review_items_waiting ON review_items (priority_rank, held_at)")

    # The decision is a second row, never an edit. The primary key allows one decision per item,
    # so if two analysts answer at once the database keeps the first and refuses the second.
    op.execute("""
        CREATE TABLE review_decisions (
            item_id     TEXT        PRIMARY KEY REFERENCES review_items (item_id),
            decision    TEXT        NOT NULL CHECK (decision IN ('approve', 'reject')),
            analyst     TEXT        NOT NULL,
            note        TEXT,
            decided_at  TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """)

    # The same append-only rule as the audit log (refuse_change comes from 0001).
    for table in ("review_items", "review_decisions"):
        op.execute(f"""
            CREATE TRIGGER {table}_no_change BEFORE UPDATE OR DELETE ON {table}
            FOR EACH ROW EXECUTE FUNCTION refuse_change()
        """)
        op.execute(f"""
            CREATE TRIGGER {table}_no_truncate BEFORE TRUNCATE ON {table}
            FOR EACH STATEMENT EXECUTE FUNCTION refuse_change()
        """)

    op.execute("GRANT SELECT, INSERT ON review_items, review_decisions TO finguard_app")


def downgrade() -> None:
    op.execute("DROP TABLE review_decisions, review_items")
