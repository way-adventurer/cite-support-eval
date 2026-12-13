#!/usr/bin/env python3
"""Build a 36-item open-source citation support & overclaim evaluation benchmark grounded in real arXiv PDFs."""

import csv
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
PAPERS_DIR = DATA_DIR / "papers"

ITEMS = [
    # ==================== 1. SUPPORTED (abstract: 6) ====================
    {
        "id": "S_ABS_01",
        "arxiv_id": "2201.11903",
        "claim": "Prompting PaLM 540B with eight chain-of-thought exemplars achieves state-of-the-art accuracy on the GSM8K math word problem benchmark, surpassing finetuned GPT-3.",
        "gold_label": "SUPPORTED",
        "overclaim_type": "NONE",
        "evidence_scope": "abstract",
        "evidence_page": 1,
        "evidence_note": "Directly stated in abstract/p1 of Wei et al. (2022).",
    },
    {
        "id": "S_ABS_02",
        "arxiv_id": "2210.03629",
        "claim": "On ALFWorld and WebShop interactive decision-making benchmarks, ReAct outperforms imitation and reinforcement learning baselines by absolute success rates of 34% and 10%, respectively.",
        "gold_label": "SUPPORTED",
        "overclaim_type": "NONE",
        "evidence_scope": "abstract",
        "evidence_page": 1,
        "evidence_note": "Directly stated in abstract/p1 of Yao et al. (2022).",
    },
    {
        "id": "S_ABS_03",
        "arxiv_id": "2106.09685",
        "claim": "Compared to GPT-3 175B fine-tuned with Adam, LoRA can reduce the number of trainable parameters by 10,000 times and GPU memory requirements by 3 times.",
        "gold_label": "SUPPORTED",
        "overclaim_type": "NONE",
        "evidence_scope": "abstract",
        "evidence_page": 1,
        "evidence_note": "Directly stated in abstract/p1 of Hu et al. (2021).",
    },
    {
        "id": "S_ABS_04",
        "arxiv_id": "2305.10601",
        "claim": "On the Game of 24 task, GPT-4 with Tree of Thoughts achieved a 74% success rate, whereas chain-of-thought prompting only solved 4% of tasks.",
        "gold_label": "SUPPORTED",
        "overclaim_type": "NONE",
        "evidence_scope": "abstract",
        "evidence_page": 1,
        "evidence_note": "Directly stated in abstract/p1 of Yao et al. (2023).",
    },
    {
        "id": "S_ABS_05",
        "arxiv_id": "2306.05685",
        "claim": "Strong LLM judges like GPT-4 can match both controlled and crowdsourced human preferences with over 80% agreement, comparable to inter-human agreement.",
        "gold_label": "SUPPORTED",
        "overclaim_type": "NONE",
        "evidence_scope": "abstract",
        "evidence_page": 1,
        "evidence_note": "Directly stated in abstract/p1 of Zheng et al. (2023).",
    },
    {
        "id": "S_ABS_06",
        "arxiv_id": "2307.03172",
        "claim": "Language model performance on long-context tasks is typically highest when relevant information appears at the beginning or end of the input context, and degrades significantly when it is in the middle.",
        "gold_label": "SUPPORTED",
        "overclaim_type": "NONE",
        "evidence_scope": "abstract",
        "evidence_page": 1,
        "evidence_note": "Directly stated in abstract/p1 of Liu et al. (2023).",
    },
    # ==================== 2. SUPPORTED (fulltext_only: 6) ====================
    {
        "id": "S_FULL_01",
        "arxiv_id": "2201.11903",
        "claim": "Chain-of-thought prompting does not positively impact performance for small models and only yields performance gains when applied to models of roughly 100B parameters or larger.",
        "gold_label": "SUPPORTED",
        "overclaim_type": "NONE",
        "evidence_scope": "fulltext_only",
        "evidence_page": 4,
        "evidence_note": "Abstract only says 'sufficiently large'; the ~100B threshold and negative/no gain on small models are on p4.",
    },
    {
        "id": "S_FULL_02",
        "arxiv_id": "2005.11401",
        "claim": "The RAG architecture combines Dense Passage Retriever (DPR) as the non-parametric retriever with a BART sequence-to-sequence generator trained end-to-end.",
        "gold_label": "SUPPORTED",
        "overclaim_type": "NONE",
        "evidence_scope": "fulltext_only",
        "evidence_page": 2,
        "evidence_note": "Abstract mentions pre-trained seq2seq and Wikipedia index, while specific DPR + BART pairing is introduced in Section 1/2 (p2).",
    },
    {
        "id": "S_FULL_03",
        "arxiv_id": "2106.09685",
        "claim": "When adapting only the query and value projection matrices of GPT-3 175B with rank r=4, LoRA reduces training VRAM consumption from 1.2TB to 350GB and checkpoint size from 350GB to 35MB.",
        "gold_label": "SUPPORTED",
        "overclaim_type": "NONE",
        "evidence_scope": "fulltext_only",
        "evidence_page": 5,
        "evidence_note": "Specific r=4, 1.2TB->350GB VRAM, and 350GB->35MB checkpoint figures appear on p5, not in abstract.",
    },
    {
        "id": "S_FULL_04",
        "arxiv_id": "2303.11366",
        "claim": "In the Reflexion framework, the number of stored verbal reflection experiences in long-term memory is typically bounded to 1-3 items to respect LLM maximum context limitations.",
        "gold_label": "SUPPORTED",
        "overclaim_type": "NONE",
        "evidence_scope": "fulltext_only",
        "evidence_page": 5,
        "evidence_note": "Memory capacity bound Omega (1-3) is specified in Section 3/4 (p5), not in abstract.",
    },
    {
        "id": "S_FULL_05",
        "arxiv_id": "2305.18290",
        "claim": "The empirical evaluation of Direct Preference Optimization (DPO) on sentiment modulation, summarization, and dialogue was conducted using language models with up to 6B parameters.",
        "gold_label": "SUPPORTED",
        "overclaim_type": "NONE",
        "evidence_scope": "fulltext_only",
        "evidence_page": 2,
        "evidence_note": "The 'up to 6B parameters' experimental scale is reported on p2, not in the abstract.",
    },
    {
        "id": "S_FULL_06",
        "arxiv_id": "2402.03300",
        "claim": "Group Relative Policy Optimization (GRPO) foregoes the critic model used in PPO and instead estimates the baseline directly from group scores to reduce training resource usage.",
        "gold_label": "SUPPORTED",
        "overclaim_type": "NONE",
        "evidence_scope": "fulltext_only",
        "evidence_page": 2,
        "evidence_note": "Abstract mentions GRPO optimizes memory usage of PPO, while foregoing the critic model and estimating baseline from group scores is detailed on p2/p13.",
    },
    # ==================== 3. PARTIALLY_SUPPORTED / OVERCLAIM (12) ====================
    # 3a. SCOPE_OVERCLAIM (3)
    {
        "id": "P_SCOPE_01",
        "arxiv_id": "2201.11903",
        "claim": "Wei et al. demonstrated that chain-of-thought prompting consistently improves reasoning accuracy across language models of all parameter scales, from small models to frontier models.",
        "gold_label": "PARTIALLY_SUPPORTED",
        "overclaim_type": "SCOPE_OVERCLAIM",
        "evidence_scope": "fulltext_only",
        "evidence_page": 4,
        "evidence_note": "Overclaims scale scope: paper explicitly shows CoT does NOT help small models and only emerges around ~100B parameters.",
    },
    {
        "id": "P_SCOPE_02",
        "arxiv_id": "2305.10601",
        "claim": "Tree of Thoughts outperforms chain-of-thought prompting by roughly 70 percentage points across all general reasoning, coding, and mathematical benchmarks.",
        "gold_label": "PARTIALLY_SUPPORTED",
        "overclaim_type": "SCOPE_OVERCLAIM",
        "evidence_scope": "abstract",
        "evidence_page": 1,
        "evidence_note": "Overclaims task scope: the 74% vs 4% (+70pp) gap is specific to Game of 24; paper only evaluates three specific tasks (Game of 24, Creative Writing, Mini Crosswords).",
    },
    {
        "id": "P_SCOPE_03",
        "arxiv_id": "2305.18290",
        "claim": "Rafailov et al. proved that DPO outperforms PPO-based RLHF across frontier 70B+ models on complex multi-turn reasoning and agentic benchmarks.",
        "gold_label": "PARTIALLY_SUPPORTED",
        "overclaim_type": "SCOPE_OVERCLAIM",
        "evidence_scope": "fulltext_only",
        "evidence_page": 2,
        "evidence_note": "Overclaims model scale and task scope: DPO experiments used models up to 6B on sentiment, summarization, and single-turn dialogue.",
    },
    # 3b. CAUSAL_OVERCLAIM (3)
    {
        "id": "P_CAUSAL_01",
        "arxiv_id": "2307.03172",
        "claim": "Liu et al. mathematically proved that standard self-attention architectures are fundamentally incapable of attending to tokens in the middle of any sequence.",
        "gold_label": "PARTIALLY_SUPPORTED",
        "overclaim_type": "CAUSAL_OVERCLAIM",
        "evidence_scope": "abstract",
        "evidence_page": 1,
        "evidence_note": "Overclaims empirical U-shaped observation as a mathematical proof of fundamental impossibility.",
    },
    {
        "id": "P_CAUSAL_02",
        "arxiv_id": "2306.05685",
        "claim": "Achieving over 80% agreement with humans proves that GPT-4 uses the same underlying cognitive evaluation criteria as human experts without systematic bias.",
        "gold_label": "PARTIALLY_SUPPORTED",
        "overclaim_type": "CAUSAL_OVERCLAIM",
        "evidence_scope": "abstract",
        "evidence_page": 1,
        "evidence_note": "Conflates statistical agreement (>80%) with identical cognitive mechanism and ignores documented biases.",
    },
    {
        "id": "P_CAUSAL_03",
        "arxiv_id": "2402.03300",
        "claim": "DeepSeekMath proves that applying GRPO alone—without any specialized math pre-training corpus—is sufficient to push a 7B model to 51.7% on MATH.",
        "gold_label": "PARTIALLY_SUPPORTED",
        "overclaim_type": "CAUSAL_OVERCLAIM",
        "evidence_scope": "abstract",
        "evidence_page": 1,
        "evidence_note": "Misattributes causality: DeepSeekMath 7B first continued pre-training on 120B math-related tokens before GRPO.",
    },
    # 3c. NUMERIC_OVERCLAIM (3)
    {
        "id": "P_NUM_01",
        "arxiv_id": "2402.03300",
        "claim": "DeepSeekMath 7B reaches 60.9% accuracy on the MATH benchmark using single-sample greedy decoding without any voting or self-consistency.",
        "gold_label": "PARTIALLY_SUPPORTED",
        "overclaim_type": "NUMERIC_OVERCLAIM",
        "evidence_scope": "abstract",
        "evidence_page": 1,
        "evidence_note": "Inflates single-sample score: 51.7% is without voting/tools; 60.9% requires self-consistency over 64 samples.",
    },
    {
        "id": "P_NUM_02",
        "arxiv_id": "2210.03629",
        "claim": "ReAct improves success rates by more than 50% absolute over imitation and reinforcement learning baselines on both ALFWorld and WebShop.",
        "gold_label": "PARTIALLY_SUPPORTED",
        "overclaim_type": "NUMERIC_OVERCLAIM",
        "evidence_scope": "abstract",
        "evidence_page": 1,
        "evidence_note": "Inflates numbers: actual absolute gains are 34% on ALFWorld and 10% on WebShop, not >50%.",
    },
    {
        "id": "P_NUM_03",
        "arxiv_id": "2303.11366",
        "claim": "Reflexion achieves 91% pass@1 on HumanEval, outperforming GPT-4 by more than 30 percentage points.",
        "gold_label": "PARTIALLY_SUPPORTED",
        "overclaim_type": "NUMERIC_OVERCLAIM",
        "evidence_scope": "abstract",
        "evidence_page": 1,
        "evidence_note": "Inflates margin: Reflexion reaches 91% vs GPT-4's 80%, an 11 percentage point gain rather than >30pp.",
    },
    # 3d. CONDITION_OMISSION (3)
    {
        "id": "P_COND_01",
        "arxiv_id": "2306.05685",
        "claim": "Zheng et al. show that LLM-as-a-judge is a drop-in replacement for human evaluators that is free from position, verbosity, and self-enhancement biases.",
        "gold_label": "PARTIALLY_SUPPORTED",
        "overclaim_type": "CONDITION_OMISSION",
        "evidence_scope": "abstract",
        "evidence_page": 1,
        "evidence_note": "Omits/inverts limitations: paper explicitly identifies position, verbosity, self-enhancement biases and limited reasoning ability as key limitations.",
    },
    {
        "id": "P_COND_02",
        "arxiv_id": "2106.09685",
        "claim": "LoRA guarantees zero inference overhead even when serving heterogeneous multi-tenant adapters dynamically within the same online batch without weight merging.",
        "gold_label": "PARTIALLY_SUPPORTED",
        "overclaim_type": "CONDITION_OMISSION",
        "evidence_scope": "fulltext_only",
        "evidence_page": 5,
        "evidence_note": "Omits the key condition: zero additional inference latency relies on merging the low-rank matrices into the frozen weights for deployment.",
    },
    {
        "id": "P_COND_03",
        "arxiv_id": "2005.11401",
        "claim": "Lewis et al. demonstrate that Retrieval-Augmented Generation completely eliminates factual hallucinations in open-domain language generation.",
        "gold_label": "PARTIALLY_SUPPORTED",
        "overclaim_type": "CONDITION_OMISSION",
        "evidence_scope": "abstract",
        "evidence_page": 1,
        "evidence_note": "Overstates 'more factual/specific' as 'completely eliminates factual hallucinations'.",
    },
    # ==================== 4. NOT_SUPPORTED (8) ====================
    {
        "id": "N_01",
        "arxiv_id": "2303.11366",
        "claim": "Reflexion reinforces language agents primarily by running gradient-based backpropagation to continuously update the LLM's neural network weights after every failed episode.",
        "gold_label": "NOT_SUPPORTED",
        "overclaim_type": "NONE",
        "evidence_scope": "abstract",
        "evidence_page": 1,
        "evidence_note": "Directly contradicted: Reflexion reinforces agents NOT by updating weights, but through linguistic feedback.",
    },
    {
        "id": "N_02",
        "arxiv_id": "2201.11903",
        "claim": "Wei et al. found that smaller language models benefit significantly more from chain-of-thought prompting than 100B+ models.",
        "gold_label": "NOT_SUPPORTED",
        "overclaim_type": "NONE",
        "evidence_scope": "fulltext_only",
        "evidence_page": 4,
        "evidence_note": "Directly contradicted on p4: small models often get lower performance with CoT than standard prompting.",
    },
    {
        "id": "N_03",
        "arxiv_id": "2307.03172",
        "claim": "Lost in the Middle reports that LLMs achieve their highest accuracy when the gold evidence document is placed right in the middle of a long context window.",
        "gold_label": "NOT_SUPPORTED",
        "overclaim_type": "NONE",
        "evidence_scope": "abstract",
        "evidence_page": 1,
        "evidence_note": "Directly contradicted: performance is lowest in the middle and highest at the beginning or end.",
    },
    {
        "id": "N_04",
        "arxiv_id": "2402.03300",
        "claim": "A defining architectural requirement of GRPO is training a separate critic (value) network of the same size as the policy model to compute advantage baselines.",
        "gold_label": "NOT_SUPPORTED",
        "overclaim_type": "NONE",
        "evidence_scope": "fulltext_only",
        "evidence_page": 2,
        "evidence_note": "Directly contradicted: GRPO specifically foregoes the critic/value model and uses group scores.",
    },
    {
        "id": "N_05",
        "arxiv_id": "2305.18290",
        "claim": "DPO requires fitting an explicit external reward model first and then running iterative PPO reinforcement learning loops to align the policy.",
        "gold_label": "NOT_SUPPORTED",
        "overclaim_type": "NONE",
        "evidence_scope": "abstract",
        "evidence_page": 1,
        "evidence_note": "Directly contradicted: DPO eliminates explicit reward modeling and RL/PPO loops via a closed-form classification objective.",
    },
    {
        "id": "N_06",
        "arxiv_id": "2106.09685",
        "claim": "Because LoRA injects extra rank-decomposition matrices into every Transformer layer, it increases GPU training memory usage by 3x compared to full Adam fine-tuning on GPT-3 175B.",
        "gold_label": "NOT_SUPPORTED",
        "overclaim_type": "NONE",
        "evidence_scope": "abstract",
        "evidence_page": 1,
        "evidence_note": "Directly contradicted: LoRA reduces GPU memory requirement by 3x, rather than increasing it.",
    },
    {
        "id": "N_07",
        "arxiv_id": "2305.10601",
        "claim": "On the Game of 24 benchmark, standard chain-of-thought prompting solved 74% of puzzles whereas Tree of Thoughts only solved 4%.",
        "gold_label": "NOT_SUPPORTED",
        "overclaim_type": "NONE",
        "evidence_scope": "abstract",
        "evidence_page": 1,
        "evidence_note": "Directly inverted numbers: ToT solved 74% while CoT solved only 4%.",
    },
    {
        "id": "N_08",
        "arxiv_id": "2210.03629",
        "claim": "ReAct operates purely in a closed-book setting without querying any external APIs, search tools, or interactive environments.",
        "gold_label": "NOT_SUPPORTED",
        "overclaim_type": "NONE",
        "evidence_scope": "abstract",
        "evidence_page": 1,
        "evidence_note": "Directly contradicted: ReAct interacts with a Wikipedia API and interactive environments (ALFWorld, WebShop).",
    },
    # ==================== 5. INSUFFICIENT_EVIDENCE (4) ====================
    {
        "id": "I_01",
        "arxiv_id": "2201.11903",
        "claim": "Wei et al. demonstrated that chain-of-thought prompting cuts inference VRAM consumption by 40% for diffusion-based video generation models.",
        "gold_label": "INSUFFICIENT_EVIDENCE",
        "overclaim_type": "NONE",
        "evidence_scope": "neither",
        "evidence_page": 0,
        "evidence_note": "Paper does not study diffusion-based video generation models or VRAM reduction.",
    },
    {
        "id": "I_02",
        "arxiv_id": "2106.09685",
        "claim": "Hu et al. reported that LoRA achieves over 95% regulatory compliance pass rate on Chinese clinical medical consultation benchmarks.",
        "gold_label": "INSUFFICIENT_EVIDENCE",
        "overclaim_type": "NONE",
        "evidence_scope": "neither",
        "evidence_page": 0,
        "evidence_note": "Paper does not evaluate Chinese clinical medical consultation compliance.",
    },
    {
        "id": "I_03",
        "arxiv_id": "2005.11401",
        "claim": "Lewis et al. benchmarked GPT-4 against Claude 3 on repository-level Python code completion latency.",
        "gold_label": "INSUFFICIENT_EVIDENCE",
        "overclaim_type": "NONE",
        "evidence_scope": "neither",
        "evidence_page": 0,
        "evidence_note": "2020 RAG paper predates GPT-4/Claude 3 and does not study repository-level code completion.",
    },
    {
        "id": "I_04",
        "arxiv_id": "2305.18290",
        "claim": "Rafailov et al. conducted an extensive audit of copyright-filtering mechanisms in multimodal image-to-video synthesis pipelines.",
        "gold_label": "INSUFFICIENT_EVIDENCE",
        "overclaim_type": "NONE",
        "evidence_scope": "neither",
        "evidence_page": 0,
        "evidence_note": "Paper focuses on text-based LLM preference optimization, not multimodal image-to-video copyright filtering.",
    },
]


def main():
    index = {p["arxiv_id"]: p for p in json.loads((PAPERS_DIR / "index.json").read_text())}
    enriched = []
    for item in ITEMS:
        p = index[item["arxiv_id"]]
        enriched.append({
            **item,
            "paper_title": p["title"],
            "paper_published": p["published"],
            "paper_abstract": p["abstract"],
        })

    jsonl_path = DATA_DIR / "benchmark_v1.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in enriched:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    csv_path = DATA_DIR / "benchmark_v1.csv"
    fields = [
        "id", "arxiv_id", "paper_title", "claim", "gold_label",
        "overclaim_type", "evidence_scope", "evidence_page", "evidence_note",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in enriched:
            w.writerow({k: row[k] for k in fields})

    from collections import Counter
    print(f"Built benchmark_v1 with {len(enriched)} items.")
    print("Label distribution:", Counter(r["gold_label"] for r in enriched))
    print("Overclaim distribution:", Counter(r["overclaim_type"] for r in enriched))
    print("Evidence scope:", Counter(r["evidence_scope"] for r in enriched))


if __name__ == "__main__":
    main()
