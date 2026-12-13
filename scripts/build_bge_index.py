#!/usr/bin/env python3
"""Precompute Top-4 fulltext chunks per benchmark claim using local BAAI/bge-m3 (pure transformers)."""

import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_HUB = Path(os.environ.get("MODEL_HUB", Path.home() / "model" / "hub")).expanduser()
DATA_DIR = BASE_DIR / "data"
PAPERS_DIR = DATA_DIR / "papers"
BGE_PATH = str(MODEL_HUB / "bge-m3")


@torch.no_grad()
def encode_texts(model, tokenizer, texts, batch_size=32, max_length=512):
    embs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(model.device)
        out = model(**enc)
        # BGE-M3 uses CLS pooling + L2 normalization
        cls_emb = F.normalize(out.last_hidden_state[:, 0], p=2, dim=-1)
        embs.append(cls_emb.cpu())
    return torch.cat(embs, dim=0)


def main():
    t0 = time.time()
    print(f"Loading BAAI/bge-m3 from {BGE_PATH}...")
    tokenizer = AutoTokenizer.from_pretrained(BGE_PATH)
    model = AutoModel.from_pretrained(BGE_PATH, torch_dtype=torch.bfloat16).to("cuda:0")
    model.eval()

    items = [json.loads(line) for line in (DATA_DIR / "benchmark_v1.jsonl").read_text().splitlines() if line.strip()]
    papers = {
        p.stem: json.loads(p.read_text())
        for p in PAPERS_DIR.glob("*.json")
        if p.name != "index.json"
    }

    paper_embs = {}
    for aid, paper in papers.items():
        texts = [c["text"] for c in paper["chunks"]]
        paper_embs[aid] = encode_texts(model, tokenizer, texts)

    claim_embs = encode_texts(model, tokenizer, [it["claim"] for it in items])

    cache = {}
    for idx, item in enumerate(items):
        aid = item["arxiv_id"]
        sims = torch.matmul(paper_embs[aid], claim_embs[idx])
        top_idx = torch.topk(sims, k=min(4, len(sims))).indices.tolist()
        chunks = papers[aid]["chunks"]
        cache[item["id"]] = [
            {**chunks[i], "bge_score": round(float(sims[i]), 4)} for i in top_idx
        ]

    out_path = DATA_DIR / "bge_top4_cache.json"
    out_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved BGE-M3 Top-4 cache for {len(cache)} items to {out_path} in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
