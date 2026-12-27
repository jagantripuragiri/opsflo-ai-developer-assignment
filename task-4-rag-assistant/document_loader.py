"""Stage 1a - load the knowledge-base documents with useful metadata."""

import logging
from pathlib import Path

from langchain_core.documents import Document

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".txt", ".md"}


def _read_header(text: str) -> tuple[str, str]:
    """Each document starts with a title line and a 'Document type: ...' line."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    title = lines[0] if lines else "Untitled"
    doc_type = next(
        (line.split(":", 1)[1].strip() for line in lines[:6] if line.lower().startswith("document type:")),
        "unknown",
    )
    return title, doc_type


def load_documents(directory: Path) -> list[Document]:
    """Read every supported file in `directory` into a LangChain Document.

    Metadata kept per document (copied onto each chunk later):
      source    - file name, shown to the user as the citation
      title     - first line of the file
      doc_type  - manual / troubleshooting guide / safety instruction / ...
      path      - path relative to the task folder
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Documents folder not found: {directory}")

    documents = []
    for file in sorted(directory.iterdir()):
        if file.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        try:
            text = file.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError) as exc:
            logger.warning("Skipping %s: %s", file.name, exc)
            continue
        if not text:
            logger.warning("Skipping empty document %s", file.name)
            continue

        title, doc_type = _read_header(text)
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": file.name,
                    "title": title,
                    "doc_type": doc_type,
                    "path": f"{directory.name}/{file.name}",
                },
            )
        )

    if not documents:
        raise ValueError(f"No readable {sorted(SUPPORTED_EXTENSIONS)} documents in {directory}")
    return documents
