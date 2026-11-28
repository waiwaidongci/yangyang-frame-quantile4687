from sqlalchemy import inspect, text

from src.config.database import Base, engine
from src.models import account, audit, dataset, review, run  # noqa: F401

#: Idempotent column additions for databases created before trial-shot support.
COLUMN_MIGRATIONS = (
    ('analysis_runs', 'trials', 'JSON'),
)


def _add_column(connection, table, column, column_type):
    existing = {item['name'] for item in inspect(connection).get_columns(table)}
    if column in existing:
        return
    if engine.dialect.name == 'postgresql':
        connection.execute(text(
            f'ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} {column_type}'))
    else:
        connection.execute(text(f'ALTER TABLE {table} ADD COLUMN {column} {column_type}'))


def bootstrap():
    Base.metadata.create_all(engine)
    with engine.begin() as connection:
        for table, column, column_type in COLUMN_MIGRATIONS:
            _add_column(connection, table, column, column_type)
