"""Opening the learning database.

SQLite, because the data is one learner's progress on one machine and a
server would be ceremony. The file lives wherever the settings say, which
defaults to ``data/learning_lab/`` — a directory that is **not** committed,
along with the database itself.

The schema is created on first use. That is the right trade for a local
educational application whose schema is versioned with the code it belongs
to: ``create_all`` is idempotent, adds any new table, and needs no migration
machinery for the overwhelmingly common change. It does *not* alter an
existing table, so a column change needs a real migration;
``migrations/learning_lab/README.md`` says how, and the version row below is
what a migration would key off.
"""

from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from custom_lllm_infereence_engine.learning_lab.database.models import Base

# Bumped when the schema changes in a way create_all cannot apply.
SCHEMA_VERSION = 1

_engine: Engine | None = None
_factory: sessionmaker | None = None


def database_url(path: Path | str) -> str:
    """A SQLite URL for a filesystem path, or an in-memory database."""

    if str(path) == ":memory:":
        return "sqlite+pysqlite:///:memory:"

    resolved = Path(path).expanduser()

    resolved.parent.mkdir(parents=True, exist_ok=True)

    return f"sqlite+pysqlite:///{resolved}"


def build_engine(path: Path | str, echo: bool = False) -> Engine:
    """Create an engine with SQLite's foot-guns addressed.

    ``check_same_thread`` is relaxed because FastAPI runs handlers on a
    thread pool, and WAL is enabled so a read during a write does not block:
    the frontend polls progress while answers are being recorded.
    """

    in_memory = str(path) == ":memory:"

    # An in-memory SQLite database belongs to its *connection*, so a pool
    # that opens a second one would hand back an empty database. StaticPool
    # keeps exactly one connection, which is what makes ":memory:" usable
    # for tests at all; a file-backed database wants the normal pool.
    extra = {"poolclass": StaticPool} if in_memory else {}

    engine = create_engine(
        database_url(path),
        echo=echo,
        connect_args={"check_same_thread": False},
        future=True,
        **extra,
    )

    with engine.connect() as connection:

        if not in_memory:
            connection.execute(text("PRAGMA journal_mode=WAL"))

        connection.execute(text("PRAGMA foreign_keys=ON"))
        connection.commit()

    return engine


def initialize(path: Path | str, echo: bool = False) -> Engine:
    """Open the database and ensure the schema exists."""

    global _engine, _factory

    _engine = build_engine(path, echo=echo)

    Base.metadata.create_all(_engine)

    _record_schema_version(_engine)

    _factory = sessionmaker(bind=_engine, expire_on_commit=False)

    return _engine


def _record_schema_version(engine: Engine) -> None:
    """Keep the schema version in the database, for a future migration."""

    with engine.connect() as connection:

        connection.execute(
            text(
                "CREATE TABLE IF NOT EXISTS learning_lab_schema ("
                "version INTEGER NOT NULL PRIMARY KEY)"
            )
        )

        existing = connection.execute(
            text("SELECT version FROM learning_lab_schema LIMIT 1")
        ).scalar()

        if existing is None:
            connection.execute(
                text(
                    "INSERT INTO learning_lab_schema (version) VALUES "
                    f"({SCHEMA_VERSION})"
                )
            )

        connection.commit()


def schema_version(engine: Engine | None = None) -> int | None:

    engine = engine or _engine

    if engine is None:
        return None

    with engine.connect() as connection:

        return connection.execute(
            text("SELECT version FROM learning_lab_schema LIMIT 1")
        ).scalar()


def get_engine() -> Engine:

    if _engine is None:
        raise RuntimeError(
            "The learning database has not been opened. Call "
            "initialize(path) first; the FastAPI application does this on "
            "startup."
        )

    return _engine


@contextmanager
def session_scope():
    """A transactional scope. Commits on success, rolls back on error."""

    if _factory is None:
        raise RuntimeError(
            "The learning database has not been opened. Call "
            "initialize(path) first."
        )

    session: Session = _factory()

    try:
        yield session
        session.commit()

    except Exception:
        session.rollback()
        raise

    finally:
        session.close()


def reset() -> None:
    """Close the database. For tests, and for a clean shutdown."""

    global _engine, _factory

    if _engine is not None:
        _engine.dispose()

    _engine = None
    _factory = None
