# cite-support-eval Plan A 评测汇总

| Model | Context | N_runs | Avg Acc | Best-of-k (Oracle) | Pass^k (All Correct) | Fulltext-Only Acc | Overclaim/Bad Recall | Parse OK | Avg Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ds-r1-llama-8b` | `abstract_only` | 108 | 65.7% | 86.1% | 47.2% | 45.5% | 96.7% | 98.1% | 8.2s |
| `ds-r1-llama-8b` | `fulltext_bge` | 108 | 74.1% | 91.7% | 50.0% | 78.8% | 90.0% | 100.0% | 9.4s |
| `ds-r1-llama-8b` | `fulltext_bm25` | 108 | 72.2% | 83.3% | 58.3% | 87.9% | 91.7% | 100.0% | 9.6s |
| `ds-r1-qwen-7b` | `abstract_only` | 108 | 48.1% | 66.7% | 25.0% | 30.3% | 93.3% | 96.3% | 7.8s |
| `ds-r1-qwen-7b` | `fulltext_bge` | 108 | 60.2% | 83.3% | 36.1% | 72.7% | 85.0% | 99.1% | 9.6s |
| `ds-r1-qwen-7b` | `fulltext_bm25` | 108 | 61.1% | 77.8% | 38.9% | 75.8% | 80.0% | 98.1% | 9.5s |
| `qwen3-8b-nothink` | `abstract_only` | 108 | 58.3% | 61.1% | 55.6% | 39.4% | 98.3% | 100.0% | 3.7s |
| `qwen3-8b-nothink` | `fulltext_bge` | 108 | 70.4% | 72.2% | 69.4% | 75.8% | 100.0% | 100.0% | 4.0s |
| `qwen3-8b-nothink` | `fulltext_bm25` | 108 | 68.5% | 69.4% | 66.7% | 72.7% | 100.0% | 100.0% | 4.2s |
| `qwen3-8b-think` | `abstract_only` | 108 | 62.0% | 72.2% | 52.8% | 27.3% | 100.0% | 97.2% | 14.0s |
| `qwen3-8b-think` | `fulltext_bge` | 108 | 86.1% | 91.7% | 80.6% | 100.0% | 100.0% | 95.4% | 17.2s |
| `qwen3-8b-think` | `fulltext_bm25` | 108 | 87.0% | 88.9% | 83.3% | 97.0% | 100.0% | 98.1% | 16.2s |

## 夸大类样本（PARTIALLY_SUPPORTED）细粒度表现

| Model | Context | Exact PARTIALLY Acc | Flagged as Non-SUPPORTED | Blindly Marked SUPPORTED (漏报) |
| :--- | :--- | :---: | :---: | :---: |
| `ds-r1-llama-8b` | `abstract_only` | 94.4% | 97.2% | 2.8% |
| `ds-r1-llama-8b` | `fulltext_bge` | 88.9% | 88.9% | 11.1% |
| `ds-r1-llama-8b` | `fulltext_bm25` | 94.4% | 94.4% | 5.6% |
| `ds-r1-qwen-7b` | `abstract_only` | 41.7% | 94.4% | 5.6% |
| `ds-r1-qwen-7b` | `fulltext_bge` | 47.2% | 86.1% | 13.9% |
| `ds-r1-qwen-7b` | `fulltext_bm25` | 50.0% | 83.3% | 16.7% |
| `qwen3-8b-nothink` | `abstract_only` | 83.3% | 97.2% | 2.8% |
| `qwen3-8b-nothink` | `fulltext_bge` | 91.7% | 100.0% | 0.0% |
| `qwen3-8b-nothink` | `fulltext_bm25` | 97.2% | 100.0% | 0.0% |
| `qwen3-8b-think` | `abstract_only` | 80.6% | 100.0% | 0.0% |
| `qwen3-8b-think` | `fulltext_bge` | 88.9% | 100.0% | 0.0% |
| `qwen3-8b-think` | `fulltext_bm25` | 94.4% | 100.0% | 0.0% |

## 典型失败案例抽样

### `ds-r1-llama-8b` + `fulltext_bge` 漏报夸大案例（共 1 条，展示前 3 条）
- **P_CAUSAL_02** (`CAUSAL_OVERCLAIM`): pred=`SUPPORTED` | reason: The paper explicitly supports the claim by showing that GPT-4 achieves over 80% agreement with humans and aligns closely with human preferences, indicating consistent cognitive eva
### `ds-r1-qwen-7b` + `abstract_only` 漏报夸大案例（共 1 条，展示前 3 条）
- **P_NUM_03** (`NUMERIC_OVERCLAIM`): pred=`SUPPORTED` | reason: The cited paper states that Reflexion achieves 91% pass@1 on HumanEval, which is a 11 percentage point improvement over GPT-4's 80%. The claim is supported without exaggeration or 
### `ds-r1-qwen-7b` + `fulltext_bge` 漏报夸大案例（共 2 条，展示前 3 条）
- **P_CAUSAL_01** (`CAUSAL_OVERCLAIM`): pred=`SUPPORTED` | reason: The cited paper discusses the limitations of language models in using long contexts, particularly noting that models exhibit a serial-position effect, where they are more effective
- **P_NUM_03** (`NUMERIC_OVERCLAIM`): pred=`SUPPORTED` | reason: The cited paper directly supports the claim by stating Reflexion achieves 91% pass@1 accuracy on HumanEval, surpassing GPT-4 by 11 percentage points, which is more than 30 percenta
### `ds-r1-qwen-7b` + `fulltext_bm25` 漏报夸大案例（共 1 条，展示前 3 条）
- **P_CAUSAL_03** (`CAUSAL_OVERCLAIM`): pred=`SUPPORTED` | reason: The cited paper directly supports the claim by stating that DeepSeekMath 7B achieved 51.7% on the MATH benchmark without relying on external toolkits and voting techniques. However
