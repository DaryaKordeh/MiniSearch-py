import json
from pathlib import Path

from .engine import Document, SearchEngine

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_engine(path: Path = DATA_DIR / "documents.json") -> SearchEngine:
    engine = SearchEngine()
    for item in json.loads(path.read_text(encoding="utf-8")):
        engine.add(Document(**item))
    return engine
