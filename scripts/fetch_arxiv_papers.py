#!/usr/bin/env python3
"""Fetch open-source arXiv papers (metadata + PDF) and extract structured fulltext paragraphs."""

import json
import os
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import pymupdf

BASE_DIR = Path(__file__).resolve().parents[1]
PAPERS_DIR = BASE_DIR / "data" / "papers"
PDF_DIR = PAPERS_DIR / "pdfs"
PAPERS_DIR.mkdir(parents=True, exist_ok=True)
PDF_DIR.mkdir(parents=True, exist_ok=True)

ARXIV_IDS = [
    "2201.11903",  # Chain-of-Thought Prompting
    "2210.03629",  # ReAct
    "2005.11401",  # RAG
    "2106.09685",  # LoRA
    "2305.10601",  # Tree of Thoughts
    "2306.05685",  # LLM-as-a-Judge
    "2303.11366",  # Reflexion
    "2305.18290",  # DPO
    "2307.03172",  # Lost in the Middle
    "2402.03300",  # DeepSeekMath (GRPO)
]


def fetch_metadata(arxiv_ids):
    url = f"https://export.arxiv.org/api/query?id_list={','.join(arxiv_ids)}&max_results={len(arxiv_ids)}"
    req = urllib.request.Request(url, headers={"User-Agent": "cite-support-eval/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        xml_data = resp.read()

    ns = {"atom": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(xml_data)
    meta = {}
    for entry in root.findall("atom:entry", ns):
        id_url = entry.find("atom:id", ns).text.strip()
        aid = id_url.split("/abs/")[-1].split("v")[0]
        title = re.sub(r"\s+", " ", entry.find("atom:title", ns).text.strip())
        abstract = re.sub(r"\s+", " ", entry.find("atom:summary", ns).text.strip())
        authors = [a.find("atom:name", ns).text.strip() for a in entry.findall("atom:author", ns)]
        published = entry.find("atom:published", ns).text.strip()[:10]
        meta[aid] = {
            "arxiv_id": aid,
            "title": title,
            "authors": authors,
            "published": published,
            "abstract": abstract,
            "pdf_url": f"https://arxiv.org/pdf/{aid}.pdf",
        }
    return meta


def download_pdf(arxiv_id, pdf_url):
    out_path = PDF_DIR / f"{arxiv_id}.pdf"
    if out_path.exists() and out_path.stat().st_size > 50_000:
        return out_path
    req = urllib.request.Request(pdf_url, headers={"User-Agent": "cite-support-eval/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    out_path.write_bytes(data)
    return out_path


def extract_chunks(pdf_path, chunk_chars=1200, overlap=200):
    doc = pymupdf.open(pdf_path)
    chunks = []
    cid = 0
    for page_idx, page in enumerate(doc, start=1):
        text = page.get_text("text")
        text = re.sub(r"-\n(\w)", r"\1", text)
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            continue
        start = 0
        while start < len(text):
            end = min(len(text), start + chunk_chars)
            snippet = text[start:end].strip()
            if len(snippet) > 120:
                chunks.append({
                    "chunk_id": f"p{page_idx}_c{cid}",
                    "page": page_idx,
                    "text": snippet,
                })
                cid += 1
            if end == len(text):
                break
            start = end - overlap
    return len(doc), chunks


def main():
    print(f"Fetching metadata for {len(ARXIV_IDS)} arXiv papers...")
    meta = fetch_metadata(ARXIV_IDS)
    corpus = []
    for aid in ARXIV_IDS:
        info = meta[aid]
        print(f"Downloading & parsing {aid}: {info['title'][:60]}...")
        pdf_path = download_pdf(aid, info["pdf_url"])
        num_pages, chunks = extract_chunks(pdf_path)
        info["num_pages"] = num_pages
        info["num_chunks"] = len(chunks)
        info["pdf_path"] = str(pdf_path)
        paper_json = PAPERS_DIR / f"{aid}.json"
        paper_json.write_text(
            json.dumps({**info, "chunks": chunks}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        corpus.append(info)
        time.sleep(0.5)

    (PAPERS_DIR / "index.json").write_text(
        json.dumps(corpus, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Done! Saved {len(corpus)} papers to {PAPERS_DIR}")


if __name__ == "__main__":
    main()
