from datetime import datetime, timezone

from app.memory.conversations import get_connection


def save_document(
    document_id: str,
    conversation_id: str,
    filename: str,
    file_path: str,
    pages: int,
    chunks: int,
) -> dict:

    now = datetime.now(timezone.utc).isoformat()

    with get_connection() as connection:

        connection.execute(
            """
            INSERT INTO documents (
                id,
                conversation_id,
                filename,
                file_path,
                pages,
                chunks,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                document_id,
                conversation_id,
                filename,
                file_path,
                pages,
                chunks,
                now,
            ),
        )

        connection.commit()

    saved = {
        "document_id": document_id,
        "conversation_id": conversation_id,
        "filename": filename,
        "file_path": file_path,
        "pages": pages,
        "chunks": chunks,
        "created_at": now,
    }

    print("SAVE_DOCUMENT metadata=", saved)

    return saved


def delete_document(document_id: str) -> bool:
    """Delete a document metadata record by ID."""

    with get_connection() as connection:
        cursor = connection.execute(
            """
            DELETE FROM documents
            WHERE id = ?
            """,
            (document_id,),
        )
        connection.commit()

        return cursor.rowcount > 0


def get_conversation_documents(
    conversation_id: str,
) -> list[dict]:

    with get_connection() as connection:

        rows = connection.execute(
            """
            SELECT
                id,
                conversation_id,
                filename,
                file_path,
                pages,
                chunks,
                created_at
            FROM documents
            WHERE conversation_id = ?
            ORDER BY created_at DESC
            """,
            (conversation_id,),
        ).fetchall()

    return [
        {
            "document_id": row["id"],
            "conversation_id": row["conversation_id"],
            "filename": row["filename"],
            "file_path": row["file_path"],
            "pages": row["pages"],
            "chunks": row["chunks"],
            "created_at": row["created_at"],
        }
        for row in rows
    ]

def get_document_by_id(document_id: str) -> dict | None:
    """Retrieve single document metadata by ID."""
    with get_connection() as connection:
        row = connection.execute(
            """
            SELECT id, conversation_id, filename, file_path, pages, chunks, created_at
            FROM documents
            WHERE id = ?
            """,
            (document_id,),
        ).fetchone()
        if not row:
            return None
        return {
            "document_id": row["id"],
            "conversation_id": row["conversation_id"],
            "filename": row["filename"],
            "file_path": row["file_path"],
            "pages": row["pages"],
            "chunks": row["chunks"],
            "created_at": row["created_at"],
        }


def update_document_chunks(document_id: str, chunks: int) -> bool:
    """Update the indexed chunk count for a document after lazy indexing."""
    with get_connection() as connection:
        cursor = connection.execute(
            """
            UPDATE documents
            SET chunks = ?
            WHERE id = ?
            """,
            (chunks, document_id),
        )
        connection.commit()
        return cursor.rowcount > 0
