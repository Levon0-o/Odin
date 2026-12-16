import sqlite3
from datetime import datetime, timezone
from pathlib import Path


class ConversationStore:
    """Opt-in, local-only SQLite storage for ODIN conversation messages.

    The desktop UI creates this store on its main thread and performs database
    operations on its single reply worker. Cross-thread use is enabled for that
    serialized access pattern; callers must not use one store concurrently.
    """

    def __init__(self, path="data/odin_memory.sqlite3"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path, check_same_thread=False)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.connection.execute("PRAGMA journal_mode = WAL")
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(conversation_id)
                    REFERENCES conversations(id)
                    ON DELETE CASCADE
            )
            """
        )
        self.connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_messages_conversation_id_id "
            "ON messages(conversation_id, id)"
        )
        self.connection.commit()

    @staticmethod
    def _now():
        return datetime.now(timezone.utc).isoformat()

    def create_conversation(self, title=""):
        now = self._now()
        cursor = self.connection.execute(
            "INSERT INTO conversations(title, created_at, updated_at) VALUES (?, ?, ?)",
            (title.strip()[:120], now, now),
        )
        self.connection.commit()
        return int(cursor.lastrowid)

    def conversation_exists(self, conversation_id):
        row = self.connection.execute(
            "SELECT 1 FROM conversations WHERE id = ?",
            (int(conversation_id),),
        ).fetchone()
        return row is not None

    def append_message(self, conversation_id, role, content):
        if role not in ("user", "assistant"):
            raise ValueError("Conversation role must be 'user' or 'assistant'.")
        if not isinstance(content, str):
            raise TypeError("Message content must be text.")
        if not self.conversation_exists(conversation_id):
            raise KeyError(f"Conversation {conversation_id} does not exist.")

        now = self._now()
        self.connection.execute(
            """
            INSERT INTO messages(conversation_id, role, content, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (int(conversation_id), role, content, now),
        )
        if role == "user":
            self.connection.execute(
                """
                UPDATE conversations
                SET title = CASE
                    WHEN title = '' THEN ?
                    ELSE title
                END,
                updated_at = ?
                WHERE id = ?
                """,
                (content.strip()[:120], now, int(conversation_id)),
            )
        else:
            self.connection.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, int(conversation_id)),
            )
        self.connection.commit()

    def load_messages(self, conversation_id, limit=40):
        if limit < 1:
            raise ValueError("Message history limit must be positive.")
        if not self.conversation_exists(conversation_id):
            raise KeyError(f"Conversation {conversation_id} does not exist.")

        rows = self.connection.execute(
            """
            SELECT role, content
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(conversation_id), int(limit)),
        ).fetchall()
        return [
            {"role": row["role"], "content": row["content"]}
            for row in reversed(rows)
        ]

    def list_conversations(self, limit=20):
        if limit < 1:
            raise ValueError("Conversation list limit must be positive.")
        rows = self.connection.execute(
            """
            SELECT id, title, created_at, updated_at
            FROM conversations
            ORDER BY updated_at DESC, id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
        return [dict(row) for row in rows]

    def delete_conversation(self, conversation_id):
        cursor = self.connection.execute(
            "DELETE FROM conversations WHERE id = ?",
            (int(conversation_id),),
        )
        self.connection.commit()
        return cursor.rowcount > 0

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Inspect or remove ODIN's local conversation history.")
    parser.add_argument("--db", default="data/odin_memory.sqlite3")
    commands = parser.add_subparsers(dest="command", required=True)

    list_parser = commands.add_parser("list", help="List saved conversations.")
    list_parser.add_argument("--limit", type=int, default=20)

    show_parser = commands.add_parser("show", help="Display messages from a conversation.")
    show_parser.add_argument("conversation_id", type=int)
    show_parser.add_argument("--limit", type=int, default=100)

    delete_parser = commands.add_parser("delete", help="Delete a conversation and its messages.")
    delete_parser.add_argument("conversation_id", type=int)
    delete_parser.add_argument("--yes", action="store_true", help="Confirm deletion without a prompt.")

    args = parser.parse_args()
    try:
        with ConversationStore(args.db) as store:
            if args.command == "list":
                for conversation in store.list_conversations(args.limit):
                    title = conversation["title"] or "(untitled)"
                    print(
                        f"{conversation['id']:>5}  {conversation['updated_at']}  {title}"
                    )
            elif args.command == "show":
                for message in store.load_messages(args.conversation_id, args.limit):
                    print(f"{message['role'].upper()}> {message['content']}")
            elif args.command == "delete":
                if not args.yes:
                    parser.error("Deletion requires --yes so it cannot happen accidentally.")
                if not store.delete_conversation(args.conversation_id):
                    parser.error(f"Conversation {args.conversation_id} was not found.")
                print(f"Deleted conversation {args.conversation_id}.")
    except (OSError, sqlite3.Error, KeyError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
