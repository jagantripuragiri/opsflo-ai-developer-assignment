"""Stage 1b - split documents into overlapping chunks."""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(documents: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    """Split documents with RecursiveCharacterTextSplitter.

    The splitter tries the separators in order - blank line, newline, sentence end,
    space - so chunks break at paragraph / numbered-step boundaries whenever possible
    instead of mid-sentence. Overlap repeats the tail of one chunk at the head of the
    next, so a step that straddles a boundary is still retrievable as a whole.

    Every chunk keeps its document's metadata plus:
      chunk_index - position of the chunk inside its source document
      chunk_id    - stable id "<source>::<index>" (also used as the vector-store id)
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[Document] = []
    for document in documents:
        for index, chunk in enumerate(splitter.split_documents([document])):
            chunk.metadata["chunk_index"] = index
            chunk.metadata["chunk_id"] = f"{chunk.metadata['source']}::{index}"
            chunks.append(chunk)
    return chunks
