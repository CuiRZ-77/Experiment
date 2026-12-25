"""Unified CLI entry point for the Local Multimodal AI Agent.

Commands:
    python main.py index_papers <dir_path> [--rebuild]
    python main.py index_images <dir_path> [--rebuild]
    python main.py add_paper <path> --topics "Topic1,Topic2" [--no-move]
    python main.py organize_papers <dir_path> --topics "Topic1,Topic2"
    python main.py search_paper <query> [--top_k 5] [--pages]
    python main.py search_image <query> [--top_k 5]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import config


def _configure_stdio():
    """Make Windows consoles safe for unicode output (GBK is the default there)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass


def _parse_topics(value: str) -> list[str]:
    return [t.strip() for t in value.replace("，", ",").split(",") if t.strip()]


def _pretty_results(items, kind: str):
    if not items:
        print("(no results)")
        return
    for i, it in enumerate(items, 1):
        score = it.get("score", 0.0)
        bar = "#" * max(1, int(round(score * 20)))
        if kind == "paper":
            title = it.get("title") or it.get("file_name")
            page = it.get("page")
            page_s = f"  p.{page}" if page else ""
            print(f"{i:>2}. [{score:.3f}] {title}{page_s}")
            print(f"     file: {it.get('file_path') or it.get('file_name')}")
            snip = (it.get("snippet") or "").replace("\n", " ")
            print(f"     {snip[:200]}{'...' if len(snip) > 200 else ''}")
            print(f"     {bar}")
        elif kind == "chunk":
            print(f"{i:>2}. [{score:.3f}] {it.get('file_name')}  p.{it.get('page')}")
            snip = (it.get("snippet") or "").replace("\n", " ")
            print(f"     {snip[:240]}{'...' if len(snip) > 240 else ''}")
        else:  # image
            print(f"{i:>2}. [{score:.3f}] {it.get('file_name')}")
            print(f"     file: {it.get('file_path')}")
            print(f"     {bar}")


def cmd_index_papers(a):
    import paper_manager as pm

    res = pm.index_papers(a.dir, rebuild=a.rebuild)
    print(f"indexed papers: {res['indexed']}, skipped (already indexed): {res['skipped']}, chunks: {res['chunks']}")
    print(f"vector db: {config.DB_DIR}  (collection: {config.PAPER_COLLECTION})")


def cmd_index_images(a):
    import image_manager as im

    res = im.index_images(a.dir, rebuild=a.rebuild)
    print(f"indexed images: {res['indexed']}, skipped (already indexed): {res['skipped']}, total found: {res['total']}")
    print(f"vector db: {config.DB_DIR}  (collection: {config.IMAGE_COLLECTION})")


def cmd_add_paper(a):
    import paper_manager as pm

    topics = _parse_topics(a.topics)
    res = pm.add_paper(a.path, topics, move=not a.no_move)
    print(f"paper : {res['file']}")
    print(f"topic : {res['topic']}  (confidence {res['confidence']:.3f})")
    print(f"moved : {res['dest']}")
    print(f"scores: {json.dumps(res['scores'], ensure_ascii=False)}")
    print("paper indexed and searchable.")


def cmd_organize_papers(a):
    import paper_manager as pm

    topics = _parse_topics(a.topics)
    res = pm.organize_papers(a.dir, topics)
    moved = res["moved"]
    print(f"organized {len(moved)} papers under {Path(a.dir).resolve()} :")
    by_topic: dict[str, list[str]] = {}
    for m in moved:
        by_topic.setdefault(m["topic"], []).append(Path(m["to"]).name)
    for t, files in sorted(by_topic.items()):
        print(f"\n  [{t}]  ({len(files)})")
        for f in files:
            print(f"    - {f}")
    idx = res["index"]
    print(f"\nindex: {idx['indexed']} new, {idx['skipped']} skipped, {idx['chunks']} chunks")


def cmd_search_paper(a):
    import paper_manager as pm

    items = pm.search_paper(a.query, top_k=a.top_k, pages=a.pages)
    _pretty_results(items, "chunk" if a.pages else "paper")


def cmd_search_image(a):
    import image_manager as im

    items = im.search_image(a.query, top_k=a.top_k)
    _pretty_results(items, "image")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="main.py",
        description="Local Multimodal AI Agent: semantic paper & image management",
    )
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("index_papers", help="Import/index a folder of PDFs into the paper vector DB")
    sp.add_argument("dir", help="directory containing PDF files")
    sp.add_argument("--rebuild", action="store_true", help="drop existing index and rebuild")
    sp.set_defaults(func=cmd_index_papers)

    sp = sub.add_parser("index_images", help="Import/index a folder of images into the image vector DB")
    sp.add_argument("dir", help="directory containing images")
    sp.add_argument("--rebuild", action="store_true", help="drop existing index and rebuild")
    sp.set_defaults(func=cmd_index_images)

    sp = sub.add_parser("add_paper", help="Classify a single PDF into a topic folder and index it")
    sp.add_argument("path", help="path to one PDF file")
    sp.add_argument("--topics", required=True, help='comma-separated topics, e.g. "CV,NLP,RL"')
    sp.add_argument("--no-move", action="store_true", help="classify but do not move the file")
    sp.set_defaults(func=cmd_add_paper)

    sp = sub.add_parser("organize_papers", help="One-click batch organization: classify all PDFs into topic folders")
    sp.add_argument("dir", help="directory of messy PDFs")
    sp.add_argument("--topics", required=True, help='comma-separated topics, e.g. "CV,NLP,RL"')
    sp.set_defaults(func=cmd_organize_papers)

    sp = sub.add_parser("search_paper", help="Semantic search over indexed papers")
    sp.add_argument("query", help="natural-language query")
    sp.add_argument("--top_k", type=int, default=config.TOP_K_DEFAULT)
    sp.add_argument("--pages", action="store_true", help="return raw page-level chunks instead of grouped files")
    sp.set_defaults(func=cmd_search_paper)

    sp = sub.add_parser("search_image", help="Text-to-image search over indexed images")
    sp.add_argument("query", help="natural-language image description")
    sp.add_argument("--top_k", type=int, default=config.TOP_K_DEFAULT)
    sp.set_defaults(func=cmd_search_image)

    return p


def main(argv=None):
    _configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except Exception as e:  # noqa: BLE001
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
