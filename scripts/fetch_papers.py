"""Download computer vision paper abstracts from the arXiv API into data/papers.jsonl.

    python -m scripts.fetch_papers

arXiv metadata, including abstracts, is released under CC0. One request every three
seconds, as arXiv asks.
"""
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

TOPICS = {
    "pose estimation": "human pose estimation",
    "action recognition": "action recognition video",
    "object detection": "object detection transformer",
    "tracking": "multi-object tracking",
    "segmentation": "semantic segmentation",
    "depth estimation": "monocular depth estimation",
    "lane detection": "lane detection",
    "efficient models": "mobile efficient network",
    "self-supervised learning": "self-supervised visual representation",
    "medical imaging": "chest x-ray classification",
}
NS = {"a": "http://www.w3.org/2005/Atom"}
OUT = Path("data/papers.jsonl")


def get(url: str, tries: int = 5) -> bytes:
    """Fetch a page. When arXiv says "too many requests", wait as long as it asks and try again."""
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "paper-fetch/1.0"})
            with urllib.request.urlopen(request, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503) or attempt == tries - 1:
                raise
            wait = e.headers.get("Retry-After", "")
            time.sleep(int(wait) if wait.isdigit() else 60 * (attempt + 1))
    raise RuntimeError("unreachable")


def fetch(phrase: str, n: int) -> list[dict]:
    words = " AND ".join(f"abs:{w}" for w in phrase.split())
    query = urllib.parse.urlencode({"search_query": f"cat:cs.CV AND {words}", "max_results": n, "sortBy": "relevance"})
    root = ET.fromstring(get(f"https://export.arxiv.org/api/query?{query}"))
    out = []
    for e in root.findall("a:entry", NS):
        out.append({
            "id": e.findtext("a:id", "", NS).rsplit("/abs/", 1)[-1].split("v")[0],
            "title": " ".join(e.findtext("a:title", "", NS).split()),
            "abstract": " ".join(e.findtext("a:summary", "", NS).split()),
            "year": int(e.findtext("a:published", "0", NS)[:4]),
            "authors": [a.findtext("a:name", "", NS) for a in e.findall("a:author", NS)],
        })
    return out


if __name__ == "__main__":
    papers = {}
    for topic, phrase in TOPICS.items():
        for p in fetch(phrase, 30):
            papers.setdefault(p["id"], {**p, "topic": topic})
        print(topic, len(papers))
        time.sleep(3)
    with OUT.open("w", encoding="utf-8") as f:
        for p in sorted(papers.values(), key=lambda p: p["id"]):
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
