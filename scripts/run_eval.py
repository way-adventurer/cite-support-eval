#!/usr/bin/env python3
"""Run local LLM evaluation for cite-support-eval (Plan A) with safe GPU memory usage & resume support."""

import argparse
import gc
import json
import math
import os
import re
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_HUB = Path(os.environ.get("MODEL_HUB", Path.home() / "model" / "hub")).expanduser()
DATA_DIR = BASE_DIR / "data"
PAPERS_DIR = DATA_DIR / "papers"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_REGISTRY = {
    "qwen3-8b-nothink": {
        "path": str(MODEL_HUB / "Qwen3-8B"),
        "enable_thinking": False,
        "max_new_tokens": 320,
    },
    "qwen3-8b-think": {
        "path": str(MODEL_HUB / "Qwen3-8B"),
        "enable_thinking": True,
        "max_new_tokens": 1024,
    },
    "ds-r1-qwen-7b": {
        "path": str(MODEL_HUB / "DeepSeek-R1-Distill-Qwen-7B"),
        "enable_thinking": None,
        "max_new_tokens": 1024,
    },
    "ds-r1-llama-8b": {
        "path": str(MODEL_HUB / "DeepSeek-R1-Distill-Llama-8B"),
        "enable_thinking": None,
        "max_new_tokens": 1024,
    },
}

VALID_LABELS = {"SUPPORTED", "PARTIALLY_SUPPORTED", "NOT_SUPPORTED", "INSUFFICIENT_EVIDENCE"}
VALID_OVERCLAIMS = {"NONE", "SCOPE_OVERCLAIM", "CAUSAL_OVERCLAIM", "NUMERIC_OVERCLAIM", "CONDITION_OMISSION"}

SYSTEM_PROMPT = """You are a rigorous scientific citation auditor.
Given a CLAIM from a citing paper and text from the CITED PAPER, decide whether the cited paper actually supports the claim.

Choose exactly ONE label:
- SUPPORTED: The cited paper explicitly supports all parts of the claim without exaggeration or missing key conditions.
- PARTIALLY_SUPPORTED: The cited paper is related and partially agrees, BUT the claim exaggerates scope/scale, turns correlation into causation, inflates numbers, or omits critical conditions/limitations stated in the paper.
- NOT_SUPPORTED: The cited paper directly contradicts the claim, reverses its findings/numbers, or makes the opposite point.
- INSUFFICIENT_EVIDENCE: The provided text from the cited paper does not address the topic/dimension stated in the claim, so support cannot be established from the provided text.

If label is PARTIALLY_SUPPORTED, also classify overclaim_type as one of:
SCOPE_OVERCLAIM, CAUSAL_OVERCLAIM, NUMERIC_OVERCLAIM, CONDITION_OMISSION.
Otherwise set overclaim_type to NONE.

Respond ONLY with a valid JSON object (no markdown fences) with keys:
{"label": "...", "overclaim_type": "...", "evidence_quote": "short verbatim quote or empty string", "reason": "1-2 concise sentences"}"""


def tokenize_bm25(text: str):
    return re.findall(r"[a-z0-9]+(?:[.%-][a-z0-9]+)*", text.lower())


def retrieve_top_k_bm25(claim: str, chunks: list, k: int = 4):
    if not chunks:
        return []
    docs = [tokenize_bm25(c["text"]) for c in chunks]
    N = len(docs)
    avgdl = sum(len(d) for d in docs) / max(N, 1)
    df = Counter()
    for d in docs:
        for t in set(d):
            df[t] += 1

    q_tokens = tokenize_bm25(claim)
    k1, b = 1.5, 0.75
    scored = []
    for idx, d in enumerate(docs):
        tf = Counter(d)
        dl = len(d)
        score = 0.0
        for t in q_tokens:
            if t not in tf:
                continue
            idf = math.log((N - df[t] + 0.5) / (df[t] + 0.5) + 1.0)
            num = tf[t] * (k1 + 1.0)
            den = tf[t] + k1 * (1.0 - b + b * dl / max(avgdl, 1.0))
            score += idf * (num / den)
        scored.append((score, idx))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [chunks[idx] for _, idx in scored[:k]]


BGE_CACHE_PATH = DATA_DIR / "bge_top4_cache.json"
BGE_CACHE = None


def get_bge_cache():
    global BGE_CACHE
    if BGE_CACHE is None and BGE_CACHE_PATH.exists():
        BGE_CACHE = json.loads(BGE_CACHE_PATH.read_text(encoding="utf-8"))
    return BGE_CACHE or {}


def build_user_prompt(item: dict, paper: dict, context_mode: str, top_k: int = 4):
    parts = [
        f"CLAIM:\n{item['claim']}\n",
        f"CITED PAPER TITLE:\n{paper['title']} ({paper['published']})\n",
        f"ABSTRACT:\n{paper['abstract']}\n",
    ]
    if context_mode == "fulltext_bm25":
        top_chunks = retrieve_top_k_bm25(item["claim"], paper["chunks"], k=top_k)
        parts.append("RETRIEVED FULLTEXT EXCERPTS:")
        for i, ch in enumerate(top_chunks, 1):
            parts.append(f"[Excerpt {i} | Page {ch['page']}]\n{ch['text']}\n")
    elif context_mode == "fulltext_bge":
        top_chunks = get_bge_cache().get(item["id"], [])[:top_k]
        parts.append("RETRIEVED FULLTEXT EXCERPTS:")
        for i, ch in enumerate(top_chunks, 1):
            parts.append(f"[Excerpt {i} | Page {ch['page']}]\n{ch['text']}\n")
    parts.append("Audit the CLAIM strictly against the provided CITED PAPER text and return JSON only.")
    return "\n".join(parts)


def parse_json_output(raw_text: str):
    # Strip <think>...</think> if present
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    # Try direct or regex JSON block extraction
    candidates = [cleaned]
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if m:
        candidates.insert(0, m.group(0))
    for cand in candidates:
        try:
            obj = json.loads(cand)
            label = str(obj.get("label", "")).strip().upper()
            overclaim = str(obj.get("overclaim_type", "NONE")).strip().upper()
            if label in VALID_LABELS:
                if overclaim not in VALID_OVERCLAIMS:
                    overclaim = "NONE"
                return {
                    "parse_ok": True,
                    "pred_label": label,
                    "pred_overclaim": overclaim,
                    "evidence_quote": str(obj.get("evidence_quote", ""))[:300],
                    "reason": str(obj.get("reason", ""))[:400],
                }
        except Exception:
            continue

    # Fallback heuristic extraction if JSON was malformed
    upper = cleaned.upper()
    pred_label = "PARSE_ERROR"
    for lab in ["PARTIALLY_SUPPORTED", "NOT_SUPPORTED", "INSUFFICIENT_EVIDENCE", "SUPPORTED"]:
        if lab in upper:
            pred_label = lab
            break
    return {
        "parse_ok": False,
        "pred_label": pred_label,
        "pred_overclaim": "NONE",
        "evidence_quote": "",
        "reason": cleaned[:300],
    }


def load_done_keys(out_path: Path):
    done = set()
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    done.add((rec["id"], rec["context_mode"], rec["repeat"]))
                except Exception:
                    pass
    return done


def run_model(model_key: str, items: list, papers: dict, context_modes: list, repeats: int, temperature: float):
    cfg = MODEL_REGISTRY[model_key]
    out_path = RESULTS_DIR / f"preds_{model_key}.jsonl"
    done = load_done_keys(out_path)

    needed_keys = [
        (item["id"], ctx_mode, rep)
        for ctx_mode in context_modes
        for rep in range(1, repeats + 1)
        for item in items
    ]
    total_needed = len(needed_keys)
    already_done = sum(1 for k in needed_keys if k in done)
    if already_done >= total_needed:
        print(f"[{model_key}] All {total_needed} requested predictions already complete. Skipping.")
        return

    print(f"[{model_key}] Loading model from {cfg['path']} (done {already_done}/{total_needed})...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(cfg["path"], trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        cfg["path"],
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=True,
    )
    model.eval()
    mem_gb = torch.cuda.memory_allocated(0) / (1024 ** 3)
    print(f"[{model_key}] Loaded in {time.time()-t0:.1f}s | Allocated VRAM: {mem_gb:.2f} GB")

    with out_path.open("a", encoding="utf-8") as fout:
        completed = already_done
        for ctx_mode in context_modes:
            for rep in range(1, repeats + 1):
                for item in items:
                    key = (item["id"], ctx_mode, rep)
                    if key in done:
                        continue
                    paper = papers[item["arxiv_id"]]
                    user_prompt = build_user_prompt(item, paper, ctx_mode)
                    messages = [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ]
                    chat_kwargs = {"tokenize": False, "add_generation_prompt": True}
                    if cfg["enable_thinking"] is not None:
                        chat_kwargs["enable_thinking"] = cfg["enable_thinking"]
                    prompt_text = tokenizer.apply_chat_template(messages, **chat_kwargs)
                    inputs = tokenizer([prompt_text], return_tensors="pt").to(model.device)

                    seed = 1000 * rep + abs(hash(item["id"])) % 10000
                    torch.manual_seed(seed)
                    t_start = time.time()
                    with torch.no_grad():
                        gen_ids = model.generate(
                            **inputs,
                            max_new_tokens=cfg["max_new_tokens"],
                            do_sample=(temperature > 0),
                            temperature=temperature if temperature > 0 else None,
                            top_p=0.95 if temperature > 0 else None,
                            pad_token_id=tokenizer.eos_token_id,
                        )
                    latency = time.time() - t_start
                    new_tokens = gen_ids[0][inputs["input_ids"].shape[1]:]
                    raw_out = tokenizer.decode(new_tokens, skip_special_tokens=True)
                    parsed = parse_json_output(raw_out)

                    rec = {
                        "model": model_key,
                        "id": item["id"],
                        "arxiv_id": item["arxiv_id"],
                        "context_mode": ctx_mode,
                        "repeat": rep,
                        "gold_label": item["gold_label"],
                        "gold_overclaim": item["overclaim_type"],
                        "evidence_scope": item["evidence_scope"],
                        "pred_label": parsed["pred_label"],
                        "pred_overclaim": parsed["pred_overclaim"],
                        "parse_ok": parsed["parse_ok"],
                        "evidence_quote": parsed["evidence_quote"],
                        "reason": parsed["reason"],
                        "raw_output_len": len(new_tokens),
                        "latency_sec": round(latency, 2),
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    completed += 1
                    if completed % 18 == 0 or completed == total_needed:
                        print(
                            f"[{model_key}] Progress {completed}/{total_needed} | "
                            f"{item['id']} ({ctx_mode}, r={rep}) -> {parsed['pred_label']} "
                            f"(gold={item['gold_label']}) [{latency:.1f}s]"
                        )

    del model
    del tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[{model_key}] Finished & freed VRAM.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        default=["qwen3-8b-nothink", "qwen3-8b-think", "ds-r1-qwen-7b"],
        choices=list(MODEL_REGISTRY.keys()),
    )
    parser.add_argument(
        "--contexts",
        nargs="+",
        default=["abstract_only", "fulltext_bm25"],
        choices=["abstract_only", "fulltext_bm25", "fulltext_bge"],
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.6)
    args = parser.parse_args()

    items = [json.loads(line) for line in (DATA_DIR / "benchmark_v1.jsonl").read_text().splitlines() if line.strip()]
    papers = {
        p.stem: json.loads(p.read_text())
        for p in PAPERS_DIR.glob("*.json")
        if p.name != "index.json"
    }

    for mk in args.models:
        run_model(mk, items, papers, args.contexts, args.repeats, args.temperature)


if __name__ == "__main__":
    main()
