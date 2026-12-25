"""Image manager: index local images with CLIP and support text-to-image search.

Uses open_clip (ViT-B-32, pretrained "openai") for image/text embeddings and
ChromaDB (persistent, embedded) as the vector store. Embeddings are L2-normalized.
"""
from __future__ import annotations

from pathlib import Path

import chromadb
import torch
from PIL import Image
from torchvision import transforms

import config

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".tif", ".tiff"}


def _client() -> chromadb.ClientAPI:
    config.DB_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(config.DB_DIR))


def _collection():
    return _client().get_or_create_collection(
        config.IMAGE_COLLECTION, metadata={"hnsw:space": "cosine"}
    )


_cached = {}


def _load_clip():
    if "clip" not in _cached:
        import open_clip

        device = config.resolve_device()
        model, _, preprocess = open_clip.create_model_and_transforms(
            config.CLIP_MODEL, pretrained=config.CLIP_PRETRAINED, device=device
        )
        model.eval()
        _cached["clip"] = (model, preprocess, open_clip.get_tokenizer(config.CLIP_MODEL), device)
    return _cached["clip"]


def _image_tensor(path: Path, preprocess):
    img = Image.open(path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return preprocess(img)


def _to_square(path: Path, preprocess):
    return _image_tensor(path, preprocess)


@torch.no_grad()
def _encode_images(images, model, preprocess, device, batch_size: int = 16):
    """images: list of PIL.Image -> list of float embeddings (normalized)."""
    out = []
    for i in range(0, len(images), batch_size):
        batch = torch.stack([preprocess(im.convert("RGB")) for im in images[i : i + batch_size]]).to(device)
        feats = model.encode_image(batch)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        out.extend(feats.cpu().tolist())
    return out


@torch.no_grad()
def _encode_text(text: str, model, tokenizer, device):
    tokens = tokenizer([text]).to(device)
    feats = model.encode_text(tokens)
    feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats[0].cpu().tolist()


def _collect_images(root: str | Path) -> list[Path]:
    root = Path(root)
    if root.is_file():
        return [root] if root.suffix.lower() in _IMAGE_EXTS else []
    if not root.exists():
        return []
    return sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
    )


def index_images(dir_path: str | Path, rebuild: bool = False, batch_size: int = 16) -> dict:
    """Index all images under `dir_path` into ChromaDB. Returns {indexed, skipped, total}."""
    imgs = _collect_images(dir_path)
    if not imgs:
        return {"indexed": 0, "skipped": 0, "total": 0}

    client = _client()
    if rebuild:
        try:
            client.delete_collection(config.IMAGE_COLLECTION)
        except Exception:  # noqa: BLE001
            pass
    col = client.get_or_create_collection(
        config.IMAGE_COLLECTION, metadata={"hnsw:space": "cosine"}
    )
    model, preprocess, tokenizer, device = _load_clip()

    # which files are already indexed (by path)
    existing = set()
    try:
        got = col.get(include=["metadatas"])
        existing = {m.get("file_path") for m in got["metadatas"]}
    except Exception:  # noqa: BLE001
        pass

    todo = [p for p in imgs if str(p.resolve()) not in existing]
    skipped = len(imgs) - len(todo)
    indexed = 0
    for start in range(0, len(todo), batch_size):
        chunk = todo[start : start + batch_size]
        pil_imgs, metas, ids = [], [], []
        for p in chunk:
            try:
                with Image.open(p) as im:
                    pil_imgs.append(im.copy())
                metas.append({"file_path": str(p.resolve()), "file_name": p.name})
                ids.append(p.name)
            except Exception as e:  # noqa: BLE001
                print(f"  ! skip unreadable image {p.name}: {e}")
        if not pil_imgs:
            continue
        embs = _encode_images(pil_imgs, model, preprocess, device)
        col.add(ids=ids, embeddings=embs, metadatas=metas)
        indexed += len(ids)
    return {"indexed": indexed, "skipped": skipped, "total": len(imgs)}


def search_image(query: str, top_k: int = config.TOP_K_DEFAULT):
    """Text-to-image retrieval: returns [{file_path, file_name, score}, ...]."""
    col = _collection()
    if col.count() == 0:
        return []
    model, _preprocess, tokenizer, device = _load_clip()
    emb = _encode_text(query, model, tokenizer, device)
    res = col.query(query_embeddings=[emb], n_results=min(top_k, col.count()))
    out = []
    for meta, dist in zip(res["metadatas"][0], res["distances"][0]):
        out.append(
            {
                "file_path": meta.get("file_path", ""),
                "file_name": meta.get("file_name", ""),
                "score": 1.0 - float(dist),
            }
        )
    return out
