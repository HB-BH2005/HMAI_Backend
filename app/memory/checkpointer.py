from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver


DB_PATH = Path("hmai_memory.db")


@asynccontextmanager
async def get_checkpointer() -> AsyncGenerator[AsyncSqliteSaver, None]:
    async with AsyncSqliteSaver.from_conn_string(
        str(DB_PATH)
    ) as checkpointer:
        await checkpointer.setup()
        yield checkpointer