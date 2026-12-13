# Cite-Support-Eval

**Can local language models tell whether a cited paper supports a claim?**

本项目评估学术引用的证据支撑与论断夸大。来自 10 篇 arXiv 论文的 36 条人工构造声明，分别使用摘要、全文 BM25 和全文 BGE-M3 检索。三个本地模型、四种推理配置、每题三次，共 1,296 条预测。

[评测集](data/benchmark_v1.jsonl) · [表格版](data/benchmark_v1.csv) · [完整指标与失败样例](results/summary_plan_a.md) · [English](#english)

## 主要结果

![Accuracy by evidence source, reliability and latency](results/paper/overview.png)

- Qwen3-8B Thinking 从仅摘要切换至全文 BM25 后，总体准确率由 62.0% 提至 87.0%。在需要正文的 11 条声明上，准确率由 27.3% 提至 97.0%。
- 四种配置下，BGE-M3 相对 BM25 的总体准确率差值约为 −0.9 至 +1.9 个百分点。样本量有限，不能据此断言两种检索方法等效。
- 在全文 BM25 条件下，DeepSeek-R1-Distill-Qwen-7B 的 Best-of-3 为 77.8%，三次均正确的比例为 38.9%。前者需要事后用标准答案选择结果。

## CPU 复算

下列命令使用归档预测，无需下载论文或模型。评分仅依赖 Python 标准库，绘图依赖 Matplotlib。

```bash
git clone https://github.com/way-adventurer/cite-support-eval.git
cd cite-support-eval
python scripts/analyze_results.py
python -m pip install -r requirements-cpu.txt
python scripts/plot_charts.py
```

## Results by model and retrieval strategy

Each row contains 108 predictions from 36 claims. Accuracy is averaged over runs. Best-of-3 and Pass³ count claims with at least one correct prediction and three correct predictions, respectively. The overclaim miss rate counts PARTIALLY_SUPPORTED claims classified as SUPPORTED. Latency is the observed mean per prediction.

| Model | Context / Retriever | Avg Acc | Best-of-3 | Pass^3 (All Correct) | Fulltext-Only (11) | Overclaim Miss Rate | Avg Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen3-8b-think`** | **`fulltext_bm25`** | **87.0%** | 88.9% | **83.3%** | 97.0% | **0.0%** | 16.2s |
| `qwen3-8b-think` | `fulltext_bge` | 86.1% | **91.7%** | 80.6% | **100.0%** | **0.0%** | 17.2s |
| `qwen3-8b-think` | `abstract_only` | 62.0% | 72.2% | 52.8% | 27.3% | 0.0% | 14.0s |
| `ds-r1-llama-8b` | `fulltext_bge` | 74.1% | 91.7% | 50.0% | 78.8% | 11.1% | 9.4s |
| `ds-r1-llama-8b` | `fulltext_bm25` | 72.2% | 83.3% | 58.3% | 87.9% | 5.6% | 9.6s |
| `ds-r1-llama-8b` | `abstract_only` | 65.7% | 86.1% | 47.2% | 45.5% | 2.8% | 8.2s |
| `qwen3-8b-nothink` | `fulltext_bge` | 70.4% | 72.2% | 69.4% | 75.8% | 0.0% | 4.0s |
| `qwen3-8b-nothink` | `fulltext_bm25` | 68.5% | 69.4% | 66.7% | 72.7% | 0.0% | 4.2s |
| `qwen3-8b-nothink` | `abstract_only` | 58.3% | 61.1% | 55.6% | 39.4% | 2.8% | 3.7s |
| `ds-r1-qwen-7b` | `fulltext_bm25` | 61.1% | 77.8% | 38.9% | 75.8% | 16.7% | 9.5s |
| `ds-r1-qwen-7b` | `fulltext_bge` | 60.2% | 83.3% | 36.1% | 72.7% | 13.9% | 9.6s |
| `ds-r1-qwen-7b` | `abstract_only` | 48.1% | 66.7% | 25.0% | 30.3% | 5.6% | 7.8s |

## Interpretation

On the BM25 runs, Qwen3-8B without thinking classified 18 NOT_SUPPORTED predictions as PARTIALLY_SUPPORTED. With thinking enabled the corresponding count was zero. The latter configuration returned 94 correct labels on the 96 trials excluding the insufficient-evidence class. The overall table includes all four labels.

A possible application is to screen with the faster configuration and review flagged claims with the slower one. The two stages were evaluated independently. End-to-end routing quality and cost remain untested.

## English

This benchmark evaluates whether a real citation supports a scientific claim. The dataset covers scope expansion, inflated metrics, causal overstatement and omitted qualifications. The four configurations use Qwen3-8B with and without thinking and two DeepSeek-R1 distilled checkpoints. See the [scorer](scripts/analyze_results.py) for the exact label rules and [summary](results/summary_plan_a.md) for parsing rates and examples.

The benchmark uses a small curated collection. Repeats measure stability on the same claims, not independent evidence of generalization. The archived predictions are sufficient to reproduce the reported metrics using the CPU commands above.

## Fresh inference on GPU

Use a separate checkout, Python 3.10+, PyMuPDF, CUDA-enabled PyTorch, Accelerate, and a Transformers version supporting Qwen3. Set `MODEL_HUB` to a local directory containing trusted checkpoints named `Qwen3-8B`, `DeepSeek-R1-Distill-Qwen-7B`, `DeepSeek-R1-Distill-Llama-8B` and `bge-m3`. Check GPU availability and replace device 0 below if needed. The full matrix requires the BGE cache. Keep the archived predictions separate because the evaluator resumes by ID.

```bash
mkdir -p reference
mv results/preds_*.jsonl reference/
python scripts/fetch_arxiv_papers.py
CUDA_VISIBLE_DEVICES=0 python scripts/build_bge_index.py

# Run local evaluation (supports resume & multi-repeat Pass^k)
CUDA_VISIBLE_DEVICES=0 python scripts/run_eval.py \
  --models qwen3-8b-nothink qwen3-8b-think ds-r1-qwen-7b ds-r1-llama-8b \
  --contexts abstract_only fulltext_bm25 fulltext_bge \
  --repeats 3

python scripts/analyze_results.py
python scripts/plot_charts.py
```

The [benchmark builder](scripts/build_benchmark.py) documents the gold labels, evidence pages and source papers. PDF versions, parsing, hardware and sampling can affect fresh runs. Model weights and paper PDFs are not distributed here.

Code license: MIT. Source papers and model weights retain their respective terms.
