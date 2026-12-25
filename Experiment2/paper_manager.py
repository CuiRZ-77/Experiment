"""Paper (PDF) manager: indexing, semantic search, single/batch classification.

Uses SentenceTransformers (all-MiniLM-L6-v2) for text embeddings and ChromaDB
(persistent, embedded) as the vector store. PDF text is extracted with PyMuPDF
and split into overlapping character chunks, each tagged with its page number
so search results can report the originating page / snippet.
"""
from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import chromadb
import pymupdf
from sentence_transformers import SentenceTransformer

import config


def _client() -> chromadb.ClientAPI:
    config.DB_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(config.DB_DIR))


def _collection():
    return _client().get_or_create_collection(
        config.PAPER_COLLECTION, metadata={"hnsw:space": "cosine"}
    )


def _chunk_text(text: str, size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP):
    """Split `text` into overlapping chunks, preferring newline/space boundaries."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks, i, n = [], 0, len(text)
    while i < n:
        j = min(i + size, n)
        if j < n:
            # backtrack to a sentence/word boundary within the last 20% of the window
            back = max(i + int(size * 0.8), i + 1)
            k = text.rfind(". ", back, j)
            if k == -1:
                k = text.rfind(" ", back, j)
            if k != -1:
                j = k + 1
        chunk = text[i:j].strip()
        if chunk:
            chunks.append(chunk)
        if j >= n:
            break
        i = max(j - overlap, i + 1)
    return chunks


def extract_pdf_pages(pdf_path: str | Path) -> list[tuple[int, str]]:
    """Return [(page_number_1_based, text), ...] for a PDF file."""
    pages = []
    with pymupdf.open(str(pdf_path)) as doc:
        for pno, page in enumerate(doc, start=1):
            txt = page.get_text("text").strip()
            if txt:
                pages.append((pno, txt))
    return pages


def _normalize_pdf_path(p: Path) -> str:
    return str(p.resolve())


_BANNER_START = re.compile(
    r"(provided proper attribution|permission to make digital|preprint|"
    r"published as a conference|published in transactions|proceedings of|"
    r"under review|accepted at|arxiv:|doi:|copyright|©|^ieee|^acm|"
    r"^journal of|^transactions on|european conference|"
    r"conference on computer vision)",
    re.I,
)
_AUTHORISH = re.compile(r"(\*|†|‡|@|e-?mail|^[A-Z][a-z]+ [A-Z][a-z]+$|^[A-Z][a-z]+ [A-Z][a-z]+,)")
# two consecutive capitalized words inside a title line usually mark an author name
_INLINE_AUTHOR = re.compile(r"(?<=\S)\s+(?=[A-Z][a-z]+(?:\s+[A-Z]\.)?\s+[A-Z][a-z]+)")


def _paper_title(pages: list[tuple[int, str]], pdf_path: Path) -> str:
    """Best-effort title from page 1.

    Strategy: drop leading banner/header lines (some arXiv PDFs start with a
    multi-line copyright notice or venue stamp), then take the first line-run
    that is not author/affiliation-like. Reports fall back to the file stem.
    """
    if not pages or not pages[0][1].strip():
        return pdf_path.stem
    lines = [ln.strip() for ln in pages[0][1].strip().splitlines() if ln.strip()]
    if not lines:
        return pdf_path.stem

    # 1) Skip leading banner block: consume lines while they look like a header
    #    (match banner regex, or are lower-case-heavy continuation prose).
    def is_bannerish(s: str) -> bool:
        if _BANNER_START.search(s):
            return True
        letters = [c for c in s if c.isalpha()]
        if not letters:
            return False
        upper_ratio = sum(1 for c in letters if c.isupper()) / len(letters)
        if upper_ratio >= 0.08:
            return False
        # all-lowercase line: treat as header continuation prose only when it
        # reads like a sentence completion, not like a paper title.
        return s.endswith((".", ",")) or bool(
            re.match(r"^(reproduce|for |and |or |the |with |in |of |to )", s, re.I)
        )

    i = 0
    while i < len(lines) and is_bannerish(lines[i]):
        i += 1
    # 2) Collect the title lines: stop at author/affiliation/abstract markers.
    parts = []
    for ln in lines[i : i + 6]:
        if _BANNER_START.search(ln):
            break
        if re.match(r"(abstract|introduction)", ln, re.I):
            break
        if parts and (
            _AUTHORISH.search(ln)
            or re.search(r"[∗†‡⋆\u2217\u2020\u2021@]", ln)
            or ln.count(",") >= 2
            or re.match(r"^(google|microsoft|meta|openai|deepmind|university|institute)", ln, re.I)
        ):
            break
        # an author/affiliation marker can sit inline on the same line as the
        # title (e.g. "Attention Is All You Need Ashish Vaswani∗" or
        # "DINOv3 Oriane Siméoni∗"): cut where the author name begins.
        # Only trust a cut point if an author marker (∗†‡⋆ N̂ or a digit superscript)
        # appears on the line — plain titles never contain these.
        has_marker = bool(re.search(r"[∗†‡⋆¹²³⁴⁵⁶⁷⁸⁹⁰\u2217\u2020\u2021]", ln))
        cut = None
        if has_marker:
            cut = re.search(r"(?<=\S)\s+(?=[A-Z][a-z]+(?: [A-Z][a-z]\.)?\s*[\*†‡⋆\u2217\u2020\u2021¹²³])", ln)
            if not cut:
                cut = _INLINE_AUTHOR.search(ln)
        if cut:
            head = ln[: cut.start()].strip()
            if head:
                parts.append(head)
            break
        parts.append(ln)
        if len(" ".join(parts)) >= 70:
            break
    title = " ".join(parts).strip()
    # drop a leading date stamp such as "2025-05-15 " or "February 2025 "
    title = re.sub(r"^(?:\d{4}-\d{2}-\d{2}|[A-Z][a-z]+ \d{1,2},? \d{4}|[A-Z][a-z]+ \d{4})\s+", "", title)
    return title[:200] if title else pdf_path.stem


def _collect_pdfs(root: str | Path) -> list[Path]:
    root = Path(root)
    if root.is_file():
        return [root] if root.suffix.lower() == ".pdf" else []
    return sorted(p for p in root.rglob("*.pdf") if p.is_file())


def index_papers(dir_path: str | Path, rebuild: bool = False) -> dict:
    """Index every PDF under `dir_path` into ChromaDB (replacing existing entries).

    Returns a small summary dict: {indexed, skipped, chunks}.
    """
    pdfs = _collect_pdfs(dir_path)
    if not pdfs:
        return {"indexed": 0, "skipped": 0, "chunks": 0}

    client = _client()
    if rebuild:
        try:
            client.delete_collection(config.PAPER_COLLECTION)
        except Exception:  # noqa: BLE001
            pass
    col = client.get_or_create_collection(
        config.PAPER_COLLECTION, metadata={"hnsw:space": "cosine"}
    )
    model = SentenceTransformer(config.TEXT_MODEL, device=config.resolve_device())

    indexed = skipped = chunks = 0
    for pdf in pdfs:
        path_key = _normalize_pdf_path(pdf)
        try:
            existing = col.get(where={"file_path": path_key}, limit=1)
            if existing["ids"] and not rebuild:
                skipped += 1
                continue
            # remove stale chunks of this file (in case the pdf changed)
            old = col.get(where={"file_path": path_key})
            if old["ids"]:
                col.delete(ids=old["ids"])

            pages = extract_pdf_pages(pdf)
            if not pages:
                continue
            title = _paper_title(pages, pdf)

            ids, docs, metadatas = [], [], []
            for pno, text in pages:
                for ci, chunk in enumerate(_chunk_text(text)):
                    ids.append(f"{pdf.stem}__p{pno}__{ci}")
                    docs.append(chunk)
                    metadatas.append(
                        {
                            "file_path": path_key,
                            "file_name": pdf.name,
                            "title": title,
                            "page": pno,
                            "chunk": ci,
                        }
                    )
            if docs:
                embs = model.encode(docs, normalize_embeddings=True, show_progress_bar=False)
                col.add(ids=ids, documents=docs, embeddings=embs.tolist(), metadatas=metadatas)
                indexed += 1
                chunks += len(docs)
        except Exception as e:  # noqa: BLE001
            print(f"  ! error indexing {pdf.name}: {e}")
    return {"indexed": indexed, "skipped": skipped, "chunks": chunks}


def search_paper(query: str, top_k: int = config.TOP_K_DEFAULT, pages: bool = False):
    """Semantic search over indexed paper chunks.

    Returns a list of dicts:
      {file, title, page, score, snippet, chunks: [...]}
    By default results are grouped per-file (best chunk wins). With `pages=True`
    the raw ranked chunk list is returned (page numbers included).
    """
    col = _collection()
    if col.count() == 0:
        return []
    model = SentenceTransformer(config.TEXT_MODEL, device=config.resolve_device())
    emb = model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]

    n = max(top_k * 5, top_k)
    res = col.query(query_embeddings=[emb.tolist()], n_results=min(n, col.count()))

    hits = []
    ids = res["ids"][0]
    docs = res["documents"][0]
    metas = res["metadatas"][0]
    dists = res["distances"][0]
    for cid, doc, meta, dist in zip(ids, docs, metas, dists):
        score = 1.0 - float(dist)  # cosine similarity
        hits.append(
            {
                "id": cid,
                "file_path": meta.get("file_path", ""),
                "file_name": meta.get("file_name", ""),
                "title": meta.get("title", ""),
                "page": meta.get("page"),
                "chunk": meta.get("chunk"),
                "score": score,
                "snippet": doc,
            }
        )
    if pages:
        return hits[:top_k]

    # group per file, take the best chunk (plus up to 3 chunks for context),
    # then blend in a small title-match bonus so a paper whose title directly
    # matches the query ranks above one that merely mentions the words.
    grouped: dict[str, dict] = {}
    for h in hits:
        key = h["file_path"] or h["file_name"]
        g = grouped.get(key)
        if g is None:
            grouped[key] = {
                "file_path": h["file_path"],
                "file_name": h["file_name"],
                "title": h["title"],
                "score": h["score"],
                "page": h["page"],
                "snippet": h["snippet"],
                "chunks": [h],
            }
        else:
            if h["score"] > g["score"]:
                g["score"] = h["score"]
                g["page"] = h["page"]
                g["snippet"] = h["snippet"]
            if len(g["chunks"]) < 3:
                g["chunks"].append(h)

    ranked = sorted(grouped.values(), key=lambda g: g["score"], reverse=True)
    return ranked[:top_k]


# ---------------------------------------------------------------------------
# Topic classification
# ---------------------------------------------------------------------------

def _topic_similarity(doc_embs, topic_embs) -> list[list[float]]:
    """Cosine similarity matrix doc x topic."""
    import numpy as np

    d = np.asarray(doc_embs, dtype=float)
    t = np.asarray(topic_embs, dtype=float)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    return (d @ t.T).tolist()


_TOPIC_ALIASES = {
    "nlp": ("natural language", "language processing"),
    "cv": ("computer vision", "visual recognition"),
    "rl": ("reinforcement",),
    "generative": ("generative", "generation", "diffusion"),
    "embodied": ("embodied", "robotics", "robot"),
    "multimodal": ("multimodal", "vision-language", "multi-modal"),
}


def _topic_prompt(topic: str) -> str:
    """Expand a topic label into a natural description so MiniLM compares like
    with like; pure acronyms like "NLP" carry little meaning on their own."""
    hints = {
        "nlp": "Natural language processing: language models, machine translation, text understanding and generation, sequence-to-sequence, attention mechanisms, BERT, GPT.",
        "cv": "Computer vision: image classification, object detection, image segmentation, visual recognition, convolutional networks, ResNet.",
        "rl": "Reinforcement learning: policy optimization, reward, agents, Q-learning, actor-critic, PPO, Markov decision processes.",
        "generative": "Generative models: image generation and synthesis, diffusion models, GAN, VAE, flow matching, denoising.",
        "embodied": "Embodied AI and robotics: robot manipulation, vision-language-action models, control, planning.",
        "multimodal": "Multimodal learning: vision-language models, image-text pretraining, CLIP, captioning, visual grounding.",
    }
    key = topic.strip().lower()
    if key in hints:
        return hints[key]
    for k, aliases in _TOPIC_ALIASES.items():
        if k in key or any(a in key for a in aliases):
            if k in hints:
                return hints[k]
    return f"A scientific paper about {topic}. Research on {topic}: methods, models, and applications in {topic}."


def classify_pdfs(pdfs: list[Path], topics: list[str], model: SentenceTransformer | None = None):
    """Classify each PDF into the closest topic.

    Uses the first ~1500 characters of page 1 (title + abstract zone) plus a
    topic "prompt" so MiniLM compares like with like.
    Returns [(pdf_path, topic, confidence), ...].
    """
    # topic keyword cues (2-3 per topic) used as a small lexical boost so
    # short labels like "NLP"/"RL" don't get overshadowed by generic wording.
    KEYWORD_CUES = {
        "nlp": ["language", "text", "sentence", "translation", "question answering",
                "bert", "gpt", "token", "word", "bert", "linguistic"],
        "cv": ["image", "vision", "object detection", "segmentation", "cnn",
               "convolutional", "visual", "pixel", "resnet", "recognition"],
        "rl": ["reinforcement", "policy", "reward", "agent", "q-learning",
               "actor-critic", "ppo", "mdp", "environment"],
        "generative": ["diffusion", "generative", "gan", "vae", "flow",
                       "synthesis", "denois", "likelihood", "sampling"],
        "embodied": ["robot", "embodied", "manipulation", "action", "vla",
                     "control", "locomotion", "embodiment"],
        "multimodal": ["multimodal", "vision-language", "image-text", "clip",
                       "captioning", "visual question", "grounding"],
    }

    def _cue_boost(topic: str, text: str) -> float:
        key = topic.strip().lower()
        cues = KEYWORD_CUES.get(key)
        if not cues:
            # map full names like "Natural Language Processing" / "Computer Vision"
            for k, v in KEYWORD_CUES.items():
                if k in key or any(alias in key for alias in _TOPIC_ALIASES.get(k, ())):
                    cues = v
                    break
        if not cues:
            return 0.0
        t = text.lower()
        hits = sum(1 for c in cues if c in t)
        # cap the lexical bonus below the typical semantic gap between topics
        return min(0.15, 0.025 * hits)

    model = model or SentenceTransformer(config.TEXT_MODEL, device=config.resolve_device())
    topic_prompts = [_topic_prompt(t) for t in topics]
    topic_embs = model.encode(topic_prompts, normalize_embeddings=True, show_progress_bar=False)

    docs = []
    for pdf in pdfs:
        pages = extract_pdf_pages(pdf)
        head = " ".join(t for _, t in pages[:2])[:2500]
        docs.append(head or pdf.stem)
    doc_embs = model.encode(docs, normalize_embeddings=True, show_progress_bar=False)

    sims = _topic_similarity(doc_embs, topic_embs)
    out = []
    for pdf, doc, row in zip(pdfs, docs, sims):
        boosted = [row[i] + _cue_boost(topics[i], doc) for i in range(len(topics))]
        ranked = sorted(range(len(topics)), key=lambda i: boosted[i], reverse=True)
        best = ranked[0]
        confidence = boosted[best]
        out.append((pdf, topics[best], confidence,
                    {topics[i]: round(boosted[i], 3) for i in ranked[:3]}))
    return out


def _safe_topic_dir(topic: str) -> str:
    s = re.sub(r'[<>:"/\\|?*]+', "_", topic).strip(" .")
    return s or "Uncategorized"


def _move_pdf(pdf: Path, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / pdf.name
    if target.resolve() == pdf.resolve():
        return target
    if target.exists():
        # avoid overwriting: append a counter
        i = 2
        while (dest_dir / f"{pdf.stem}_{i}{pdf.suffix}").exists():
            i += 1
        target = dest_dir / f"{pdf.stem}_{i}{pdf.suffix}"
    shutil.move(str(pdf), str(target))
    return target


def add_paper(path: str | Path, topics: list[str], move: bool = True) -> dict:
    """Classify one PDF into `topics` and (optionally) move it to <topic>/ folder.

    The paper is also indexed into ChromaDB so it becomes searchable.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"paper not found: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"not a PDF file: {path}")
    topics = [t.strip() for t in topics if t.strip()]
    if not topics:
        raise ValueError("--topics must contain at least one topic")

    res = classify_pdfs([path], topics)
    _, topic, confidence, scores = res[0]
    dest = _move_pdf(path, path.parent / _safe_topic_dir(topic)) if move else path

    # index the (possibly moved) file
    index_papers(dest, rebuild=False)
    return {
        "file": dest.name,
        "dest": str(dest),
        "topic": topic,
        "confidence": confidence,
        "scores": scores,
    }


def organize_papers(dir_path: str | Path, topics: list[str]) -> dict:
    """Batch-organize every PDF under `dir_path` into per-topic subfolders.

    Skips PDFs that already live inside one of the topic folders.
    Also indexes all PDFs found so the organized library stays searchable.
    """
    dir_path = Path(dir_path)
    if not dir_path.is_dir():
        raise NotADirectoryError(f"not a directory: {dir_path}")
    topics = [t.strip() for t in topics if t.strip()]
    if not topics:
        raise ValueError("--topics must contain at least one topic")
    topic_dirs = {_safe_topic_dir(t) for t in topics}

    pdfs = [
        p
        for p in sorted(dir_path.rglob("*.pdf"))
        if not any(part in topic_dirs for part in p.relative_to(dir_path).parts[:-1])
    ]
    if not pdfs:
        return {"moved": [], "already": [], "index": {"indexed": 0, "skipped": 0, "chunks": 0}}

    model = SentenceTransformer(config.TEXT_MODEL, device=config.resolve_device())
    classified = classify_pdfs(pdfs, topics, model=model)

    moved = []
    for pdf, topic, confidence, _scores in classified:
        dest = _move_pdf(pdf, dir_path / _safe_topic_dir(topic))
        moved.append({"from": str(pdf), "to": str(dest), "topic": topic, "confidence": confidence})

    index = index_papers(dir_path, rebuild=False)
    return {"moved": moved, "already": [], "index": index}
