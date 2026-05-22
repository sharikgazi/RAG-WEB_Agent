import json
from pathlib import Path
from typing import Dict, List, Optional

from ingest import ingest_pipeline


class VectorStoreManager:
    """Corpus index plus per-session uploads without re-indexing the full corpus."""

    def __init__(self, persist_path: Optional[Path] = None):
        self.corpus: List[Dict] = []
        self.uploads: Dict[str, List[Dict]] = {}
        self.persist_path = persist_path
        if persist_path and persist_path.exists():
            self._load()

    def _load(self) -> None:
        payload = json.loads(self.persist_path.read_text(encoding="utf-8"))
        self.corpus = payload.get("corpus", [])
        self.uploads = payload.get("uploads", {})

    def save(self) -> None:
        if not self.persist_path:
            return
        self.persist_path.write_text(
            json.dumps({"corpus": self.corpus, "uploads": self.uploads}),
            encoding="utf-8",
        )

    def ingest_corpus_file(self, file_path: str, doc_id: Optional[str] = None) -> int:
        vectors = ingest_pipeline(file_path, doc_id=doc_id)
        self.corpus.extend(vectors)
        self.save()
        return len(vectors)

    def ingest_upload(self, file_path: str, upload_id: str) -> int:
        vectors = ingest_pipeline(file_path, doc_id=upload_id)
        self.uploads[upload_id] = vectors
        self.save()
        return len(vectors)

    def all_vectors(self, upload_ids: Optional[List[str]] = None) -> List[Dict]:
        combined = list(self.corpus)
        if upload_ids:
            for upload_id in upload_ids:
                combined.extend(self.uploads.get(upload_id, []))
        return combined

    def scoped_vectors(
        self,
        scope: str,
        upload_id: Optional[str] = None,
    ) -> List[Dict]:
        if scope == "upload" and upload_id:
            return self.uploads.get(upload_id, [])
        if scope == "corpus":
            return self.corpus
        if scope == "all":
            return self.all_vectors([upload_id] if upload_id else None)
        return self.corpus
