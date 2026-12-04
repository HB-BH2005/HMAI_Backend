from pathlib import Path

from langchain_chroma import Chroma

from app.rag.embeddings import embeddings
from app.config import CHROMA_DB_DIR, COLLECTION_NAME

vectorstore = Chroma(
    persist_directory=str(CHROMA_DB_DIR),
    embedding_function=embeddings,
    collection_name=COLLECTION_NAME
)

# retriever = vectorstore.as_retriever(
#     search_type="similarity",
#     search_kwargs={
#         "k": 8,
#         "filter": {
#             "conversation_id": conversation_id
#         }
#     }
# )