import sqlite3

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


# ---------------------------------------------------------
# Conversation metadata database
# ---------------------------------------------------------

DB_PATH = Path("hmai_conversations.db")


# ---------------------------------------------------------
# LangGraph checkpoint database
# ---------------------------------------------------------
#
# IMPORTANT:
# This database is separate from the application conversation
# metadata database above.
#
# We DO NOT import the LangGraph checkpointer object here.
# The checkpointer is now managed by FastAPI lifespan because
# we use AsyncSqliteSaver.
#
# This module only needs direct SQLite access for the
# delete_conversation() cleanup operation.
# ---------------------------------------------------------

MEMORY_DB_PATH = Path("hmai_memory.db")


# ---------------------------------------------------------
# Application database connection
# ---------------------------------------------------------

def get_connection():
    """
    Open a connection to the application conversation database.
    """

    connection = sqlite3.connect(DB_PATH)

    connection.row_factory = sqlite3.Row

    return connection


# ---------------------------------------------------------
# LangGraph memory database connection
# ---------------------------------------------------------

def get_memory_connection():
    """
    Open a connection to the LangGraph checkpoint database.

    CHANGED:
    We no longer depend on the global LangGraph checkpointer
    object. This is important because the application now uses
    AsyncSqliteSaver managed by FastAPI lifespan.
    """

    connection = sqlite3.connect(
        MEMORY_DB_PATH,
        check_same_thread=False,
    )

    connection.row_factory = sqlite3.Row

    return connection


# ---------------------------------------------------------
# Initialize conversation database
# ---------------------------------------------------------

def init_database():
    """
    Create the application tables if they do not exist.
    """

    with get_connection() as connection:

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                file_path TEXT NOT NULL,
                pages INTEGER NOT NULL,
                chunks INTEGER NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )

        connection.commit()


# ---------------------------------------------------------
# Create conversation
# ---------------------------------------------------------

def create_conversation(
    title: str = "New conversation",
) -> dict:
    """
    Create a new conversation.
    """

    conversation_id = str(uuid4())

    now = datetime.now(timezone.utc).isoformat()

    with get_connection() as connection:

        connection.execute(
            """
            INSERT INTO conversations (
                id,
                title,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                conversation_id,
                title,
                now,
                now,
            ),
        )

        connection.commit()

    return {
        "id": conversation_id,
        "title": title,
        "created_at": now,
        "updated_at": now,
    }


# ---------------------------------------------------------
# List conversations
# ---------------------------------------------------------

def list_conversations() -> list[dict]:
    """
    Return all conversations ordered by latest update.
    """

    with get_connection() as connection:

        rows = connection.execute(
            """
            SELECT
                id,
                title,
                created_at,
                updated_at
            FROM conversations
            ORDER BY updated_at DESC
            """
        ).fetchall()

    return [dict(row) for row in rows]


# ---------------------------------------------------------
# Get conversation metadata
# ---------------------------------------------------------

def get_conversation(
    conversation_id: str,
) -> dict | None:
    """
    Return conversation metadata.
    """

    with get_connection() as connection:

        row = connection.execute(
            """
            SELECT
                id,
                title,
                created_at,
                updated_at
            FROM conversations
            WHERE id = ?
            """,
            (conversation_id,),
        ).fetchone()

    if row is None:
        return None

    return dict(row)


# ---------------------------------------------------------
# Delete conversation
# ---------------------------------------------------------

def delete_conversation(
    thread_id: str,
) -> bool:
    """
    Delete a conversation completely.

    Removes:

    1. Conversation metadata from hmai_conversations.db
    2. LangGraph writes/checkpoints from hmai_memory.db

    Returns:
        True  -> conversation or LangGraph memory existed
        False -> nothing existed
    """

    # -----------------------------------------------------
    # Check whether conversation metadata exists
    # -----------------------------------------------------

    with get_connection() as connection:

        row = connection.execute(
            """
            SELECT id
            FROM conversations
            WHERE id = ?
            """,
            (thread_id,),
        ).fetchone()

    # -----------------------------------------------------
    # Check whether LangGraph memory exists
    # -----------------------------------------------------
    #
    # CHANGED:
    # We directly inspect the SQLite database instead of
    # accessing checkpointer.conn.
    #
    # This avoids coupling application memory code to the
    # AsyncSqliteSaver object.
    # -----------------------------------------------------

    memory_exists = False

    with get_memory_connection() as memory_connection:

        cursor = memory_connection.cursor()

        cursor.execute(
            """
            SELECT COUNT(*)
            FROM checkpoints
            WHERE thread_id = ?
            """,
            (thread_id,),
        )

        checkpoint_count = cursor.fetchone()[0]

        if checkpoint_count > 0:
            memory_exists = True

    # -----------------------------------------------------
    # If neither exists, conversation does not exist
    # -----------------------------------------------------

    if row is None and not memory_exists:
        return False

    # -----------------------------------------------------
    # Delete LangGraph writes/checkpoints
    # -----------------------------------------------------
    #
    # CHANGED:
    # Direct SQLite cleanup instead of:
    #
    #     checkpointer.conn.cursor()
    #
    # because the checkpointer is now async/lifespan-managed.
    # -----------------------------------------------------

    with get_memory_connection() as memory_connection:

        cursor = memory_connection.cursor()

        cursor.execute(
            """
            DELETE FROM writes
            WHERE thread_id = ?
            """,
            (thread_id,),
        )

        cursor.execute(
            """
            DELETE FROM checkpoints
            WHERE thread_id = ?
            """,
            (thread_id,),
        )

        memory_connection.commit()

    # -----------------------------------------------------
    # Delete application conversation metadata
    # -----------------------------------------------------

    with get_connection() as connection:

        connection.execute(
            """
            DELETE FROM conversations
            WHERE id = ?
            """,
            (thread_id,),
        )

        connection.commit()

    return True


# ---------------------------------------------------------
# Update conversation title
# ---------------------------------------------------------

def update_conversation_title(
    conversation_id: str,
    title: str,
) -> bool:
    """
    Update a conversation title.
    """

    now = datetime.now(timezone.utc).isoformat()

    with get_connection() as connection:

        cursor = connection.execute(
            """
            UPDATE conversations
            SET
                title = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (
                title,
                now,
                conversation_id,
            ),
        )

        connection.commit()

        return cursor.rowcount > 0


# ---------------------------------------------------------
# Update conversation timestamp
# ---------------------------------------------------------

def touch_conversation(
    conversation_id: str,
) -> bool:
    """
    Update the conversation's updated_at timestamp.
    """

    now = datetime.now(timezone.utc).isoformat()

    with get_connection() as connection:

        cursor = connection.execute(
            """
            UPDATE conversations
            SET updated_at = ?
            WHERE id = ?
            """,
            (
                now,
                conversation_id,
            ),
        )

        connection.commit()

        return cursor.rowcount > 0