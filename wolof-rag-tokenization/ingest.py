"""Indexation : lit les PDF/TXT de knowledge_base/ et construit la base ChromaDB.

Usage : python ingest.py
Aucun document n'est généré automatiquement : placez vos propres sources dans knowledge_base/.
"""
from __future__ import annotations

import shutil
import sys

import config
from common import get_embeddings


def load_documents():
    from langchain_community.document_loaders import PyPDFLoader, TextLoader

    docs = []
    files = sorted(
        p for p in config.KB_DIR.glob("**/*") if p.suffix.lower() in {".pdf", ".txt"}
    )
    for path in files:
        loader = PyPDFLoader(str(path)) if path.suffix.lower() == ".pdf" else TextLoader(
            str(path), encoding="utf-8"
        )
        loaded = loader.load()
        for d in loaded:
            d.metadata["source"] = path.name
        docs.extend(loaded)
        print(f"  {path.name} : {len(loaded)} page(s)/bloc(s)")
    return docs


def main() -> int:
    docs = load_documents()
    if not docs:
        print(
            f"Aucun document dans {config.KB_DIR}. Ajoutez des PDF/TXT (voir knowledge_base/README.md).",
            file=sys.stderr,
        )
        return 1

    from langchain_chroma import Chroma
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(docs)
    print(f"{len(docs)} document(s) -> {len(chunks)} chunks")

    if config.CHROMA_DIR.exists():
        shutil.rmtree(config.CHROMA_DIR)  # reconstruction propre, pas de doublons
    # Chroma >= 0.4 persiste automatiquement : plus d'appel à .persist().
    Chroma.from_documents(
        chunks, get_embeddings(), persist_directory=str(config.CHROMA_DIR)
    )
    print(f"Base vectorielle écrite dans {config.CHROMA_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
