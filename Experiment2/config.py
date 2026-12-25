"""Central configuration for the Local Multimodal AI Agent.

All paths are resolved relative to the project root so the project is portable.
"""
from __future__ import annotations

import os
from pathlib import Path

# HuggingFace endpoint fallback: direct huggingface.co can time out on some
# networks; hf-mirror.com is a popular mirror. Override with HF_ENDPOINT if needed.
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
PAPERS_RAW_DIR = DATA_DIR / "papers_raw"
IMAGES_DIR = DATA_DIR / "images"

# Vector databases (persistent, embedded ChromaDB)
DB_DIR = ROOT / ".chroma"
PAPER_COLLECTION = "papers"
IMAGE_COLLECTION = "images"

# Models
TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CLIP_MODEL = "ViT-B-32"
CLIP_PRETRAINED = "openai"

# Paper processing
CHUNK_SIZE = 500          # characters per chunk (papers are pre-chunked for retrieval)
CHUNK_OVERLAP = 80
TOP_K_DEFAULT = 5         # results returned by search commands
MAX_ABSTRACT_CHARS = 1200  # reserved; chunk text is capped at CHUNK_SIZE

# Device: "cuda" if available else "cpu" (auto-detected at runtime)
def resolve_device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:  # noqa: BLE001
        pass
    return "cpu"
