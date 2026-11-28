"""SQLite-backed accounts and conversations."""
import json
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path

from .config import settings

CONTEXT_MESSAGE_LIMIT = 120
MESSAGE_RETENTION_LIMIT = 300


class DuplicateEmailError(ValueError):
    """Raised when an account already exists for an email address."""


class ConversationStore:
    def __init__(self, path=None):
        self.path = Path(path or settings.data_path) / "conversations.sqlite3"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute(
                """CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )"""
            )
            db.execute(
                """CREATE TABLE IF NOT EXISTS conversations (
                    session_id TEXT PRIMARY KEY,
                    user_id INTEGER REFERENCES users(id) ON DELETE CASCADE,
                    title TEXT NOT NULL DEFAULT 'New chat',
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )"""
            )
            conversation_columns = {
                row["name"] for row in db.execute("PRAGMA table_info(conversations)")
            }
            if "user_id" not in conversation_columns:
                db.execute(
                    "ALTER TABLE conversations ADD COLUMN user_id INTEGER REFERENCES users(id) ON DELETE CASCADE"
                )
            if "title" not in conversation_columns:
                db.execute(
                    "ALTER TABLE conversations ADD COLUMN title TEXT NOT NULL DEFAULT 'New chat'"
                )
            if "updated_at" not in conversation_columns:
                db.execute(
                    "ALTER TABLE conversations ADD COLUMN updated_at TEXT NOT NULL DEFAULT ''"
                )
            db.execute(
                """CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL REFERENCES conversations(session_id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    sources TEXT NOT NULL DEFAULT '[]',
                    fallback INTEGER NOT NULL DEFAULT 0,
                    generation TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )"""
            )
            message_columns = {
                row["name"] for row in db.execute("PRAGMA table_info(messages)")
            }
            if "generation" not in message_columns:
                db.execute(
                    "ALTER TABLE messages ADD COLUMN generation TEXT NOT NULL DEFAULT ''"
                )
            db.execute(
                "CREATE INDEX IF NOT EXISTS messages_session_id ON messages(session_id,id)"
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS conversations_user_updated ON conversations(user_id,updated_at)"
            )

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA busy_timeout=15000")
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def create_user(self, email, password_hash):
        try:
            with self._db() as db:
                cursor = db.execute(
                    "INSERT INTO users(email,password_hash) VALUES(?,?)",
                    (email, password_hash),
                )
                return cursor.lastrowid
        except sqlite3.IntegrityError as exc:
            if "users.email" in str(exc).lower() or "unique" in str(exc).lower():
                raise DuplicateEmailError(email) from exc
            raise

    def user_by_email(self, email):
        with self._db() as db:
            row = db.execute(
                "SELECT id,email,password_hash FROM users WHERE email=?",
                (email,),
            ).fetchone()
        return dict(row) if row else None

    def user_by_id(self, user_id):
        with self._db() as db:
            row = db.execute(
                "SELECT id,email FROM users WHERE id=?",
                (user_id,),
            ).fetchone()
        return dict(row) if row else None

    def create(self, user_id=None):
        key = str(uuid.uuid4())
        with self._db() as db:
            db.execute(
                "INSERT INTO conversations(session_id,user_id) VALUES(?,?)",
                (key, user_id),
            )
        return key

    def exists(self, key, user_id=None):
        with self._db() as db:
            if user_id is None:
                row = db.execute(
                    "SELECT 1 FROM conversations WHERE session_id=?",
                    (key,),
                ).fetchone()
            else:
                row = db.execute(
                    "SELECT 1 FROM conversations WHERE session_id=? AND user_id=?",
                    (key, user_id),
                ).fetchone()
        return row is not None

    def list_for_user(self, user_id):
        with self._db() as db:
            rows = db.execute(
                """SELECT c.session_id,c.title,c.created_at,c.updated_at,
                    (SELECT content FROM messages m
                     WHERE m.session_id=c.session_id AND m.role='user'
                     ORDER BY m.id LIMIT 1) AS preview
                    FROM conversations c
                    WHERE c.user_id=?
                    ORDER BY c.updated_at DESC,c.created_at DESC""",
                (user_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def history(self, key, limit=CONTEXT_MESSAGE_LIMIT, user_id=None):
        with self._db() as db:
            if user_id is None:
                rows = db.execute(
                    """SELECT role,content,sources FROM messages
                    WHERE session_id=? ORDER BY id DESC LIMIT ?""",
                    (key, limit),
                ).fetchall()
            else:
                rows = db.execute(
                    """SELECT m.role,m.content,m.sources FROM messages m
                    JOIN conversations c ON c.session_id=m.session_id
                    WHERE m.session_id=? AND c.user_id=?
                    ORDER BY m.id DESC LIMIT ?""",
                    (key, user_id, limit),
                ).fetchall()
        history = []
        for row in reversed(rows):
            message = {"role": row["role"], "content": row["content"]}
            sources = json.loads(row["sources"] or "[]")
            if sources:
                message["sources"] = sources
            history.append(message)
        return history

    def messages(self, key, limit=MESSAGE_RETENTION_LIMIT, user_id=None):
        with self._db() as db:
            if user_id is None:
                rows = db.execute(
                    """SELECT role,content,sources,fallback,generation FROM (
                        SELECT * FROM messages WHERE session_id=?
                        ORDER BY id DESC LIMIT ?
                    ) ORDER BY id""",
                    (key, limit),
                ).fetchall()
            else:
                rows = db.execute(
                    """SELECT m.role,m.content,m.sources,m.fallback,m.generation
                    FROM (
                        SELECT * FROM messages WHERE session_id=?
                        ORDER BY id DESC LIMIT ?
                    ) m
                    JOIN conversations c ON c.session_id=m.session_id
                    WHERE c.user_id=? ORDER BY m.id""",
                    (key, limit, user_id),
                ).fetchall()
        return [
            {
                "role": row["role"],
                "text": row["content"],
                "sources": json.loads(row["sources"] or "[]"),
                "fallback": bool(row["fallback"]),
                "generation": row["generation"] or None,
            }
            for row in rows
        ]

    def append_turn(self, key, user, result, user_id=None):
        answer = str(result.get("answer", ""))
        with self._db() as db:
            if user_id is None:
                db.execute(
                    "INSERT OR IGNORE INTO conversations(session_id) VALUES(?)",
                    (key,),
                )
            else:
                owner = db.execute(
                    "SELECT 1 FROM conversations WHERE session_id=? AND user_id=?",
                    (key, user_id),
                ).fetchone()
                if owner is None:
                    raise ValueError("Conversation does not belong to this account")
            db.executemany(
                """INSERT INTO messages(session_id,role,content,sources,fallback,generation)
                VALUES(?,?,?,?,?,?)""",
                [
                    (key, "user", user, "[]", 0, ""),
                    (
                        key,
                        "assistant",
                        answer,
                        json.dumps(result.get("sources", [])),
                        int(bool(result.get("fallback"))),
                        result.get("generation", "") or "",
                    ),
                ],
            )
            db.execute(
                """UPDATE conversations
                SET title=CASE WHEN title='New chat' THEN ? ELSE title END,
                    updated_at=CURRENT_TIMESTAMP
                WHERE session_id=?""",
                (" ".join(user.split())[:80] or "New chat", key),
            )
            db.execute(
                """DELETE FROM messages WHERE session_id=? AND id NOT IN (
                    SELECT id FROM messages WHERE session_id=?
                    ORDER BY id DESC LIMIT ?
                )""",
                (key, key, MESSAGE_RETENTION_LIMIT),
            )

    def delete_for_user(self, key, user_id):
        with self._db() as db:
            row = db.execute(
                "SELECT 1 FROM conversations WHERE session_id=? AND user_id=?",
                (key, user_id),
            ).fetchone()
            if row is None:
                return False
            db.execute("DELETE FROM messages WHERE session_id=?", (key,))
            db.execute(
                "DELETE FROM conversations WHERE session_id=? AND user_id=?",
                (key, user_id),
            )
        return True


conversations = ConversationStore()
