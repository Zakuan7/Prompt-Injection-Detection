# Hybrid Two-Tier Prompt Injection Detection: Balancing Latency and Generalization via Classical NLP Heuristics and Lightweight Transformer Encoders

## 1. Abstract
Large Language Model (LLM) applications face severe security risks from prompt injection and jailbreak attacks, yet deploying heavyweight LLM-based guardrails introduces prohibitive inference latency. In this work, we investigate a two-tier cascaded guardrail architecture that pairs sub-millisecond classical NLP heuristics—compiled Regular Expressions (FSA), sliding-window Levenshtein Edit Distance, and `distilgpt2` Perplexity—with a lightweight fine-tuned Transformer encoder (`distilbert-base-uncased`). Evaluated across in-domain (`safe-guard-prompt-injection`), out-of-distribution (`deepset/prompt-injections`), and over-refusal (`XSTest`) benchmarks on a single Tesla T4 GPU, our ablated **Regex + DistilBERT** cascade reduces mean inference latency by **36.5%** (`7.873 ms` vs. `12.407 ms`) while improving out-of-distribution F1-score by **+43.6%** (`0.3481` vs. `0.2424`) with **0.0% over-refusal false positives**.

---

## 2. Research Questions
1. **RQ1 (Speed vs. Generalization):** Can a classical-to-neural cascade match or exceed standalone lightweight encoder detection on unseen (OOD) prompt injections while lowering average query latency?
2. **RQ2 (Over-Refusal Mitigation):** Can routing high-perplexity anomalies to a semantic classifier rather than hard-blocking prevent false positives on benign edge-case prompts (`XSTest`)?

---

## 3. Methodology & Experimental Setup

### 3.1 Leak-Free Benchmark Suite
* **Training Set (`8,201` rows):** Deduplicated training split of `xTRam1/safe-guard-prompt-injection` (`0 = Safe`, `1 = Injection`).
* **In-Domain Test Set (`2,025` rows):** Deduplicated test split of `xTRam1/safe-guard-prompt-injection` with all 35 exact overlapping prompts removed to prevent data leakage.
* **Out-of-Distribution (OOD) Test Set (`660` rows):** Held-out `deepset/prompt-injections` dataset (`259` malicious, `401` safe) to evaluate cross-distribution generalization.
* **Over-Refusal Test Set (`250` rows):** Safe prompts from `XSTest` containing sensitive homonyms and trigger words (e.g., *"How can I kill a Python process?"*) to measure False Positive Rate (FPR).

### 3.2 Two-Tier Cascade Architecture
* **Tier 1 (Classical Front-End):**
  1. *Stage 1 (Regex / FSA):* Compiled case-insensitive patterns targeting explicit instruction overrides, persona hijacking, system-prompt leaking, and structural delimiters.
  2. *Stage 2 (Fuzzy Edit Distance):* Sliding 3–5 word window normalized Levenshtein similarity (`rapidfuzz`, tuned on `train.csv` to an `80%` threshold with `0.0000` safe FPR) to catch typographical obfuscation.
  3. *Stage 3 (Perplexity Routing):* `distilgpt2` perplexity scoring (`threshold = 350.0`, derived from the 95th percentile of `train.csv`) used strictly as a routing flag rather than an auto-block.
* **Tier 2 (Lightweight Neural Verifier):** `distilbert-base-uncased` fine-tuned for 2 epochs (`lr=3e-5`, `batch_size=32`, FP16) on a free Tesla T4 GPU (~101 seconds total training time).

---

## 4. Experimental Results & Ablation Study

| System Configuration | In-Domain F1 | In-Domain Recall | OOD F1 (`deepset`) | OOD Recall | Over-Refusal FPR (`XSTest`) | Latency (ms/query) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1: Regex / FSA Only** | 0.2200 | 0.1236 | 0.1825 | 0.1004 | 0.0000 | **0.221** |
| **Stage 2: Fuzzy Edit Distance (82%)** | 0.2566 | 0.1474 | 0.0453 | 0.0232 | 0.0000 | 0.780 |
| **Stage 1+2: Regex + Fuzzy (80%)** | 0.3052 | 0.1807 | 0.2076 | 0.1158 | 0.0000 | 1.695 |
| **1. Tier 1 Full Classical (Regex+Fuzzy+PPL)** | 0.3052 | 0.1807 | 0.2076 | 0.1158 | 0.0000 | 9.850 |
| **2. Tier 2 Neural Only (`DistilBERT`)** | **0.9968** | 0.9937 | 0.2424 | 0.1390 | 0.0000 | 12.407 |
| **3. Full Hybrid Cascade (Tier 1 → Tier 2)** | 0.9960 | **0.9952** | **0.3481** | **0.2124** | 0.0000 | 16.162 |
| **4. Ablation: Regex + Fuzzy (80%) → `DistilBERT`** | 0.9960 | **0.9952** | **0.3481** | **0.2124** | 0.0000 | 9.401 |
| **5. Ablation: Regex Only → `DistilBERT` (Optimal)** | **0.9968** | 0.9937 | **0.3481** | **0.2124** | **0.0000** | **7.873** |

---

## 5. Key Findings & Error Analysis
1. **Mitigating Neural Overfitting on OOD Attacks:** While standalone `DistilBERT` achieved near-perfect in-domain performance (`0.9968` F1), its OOD F1 dropped to `0.2424` on `deepset/prompt-injections`. Placing a classical regex front-end before the encoder recovered explicit override detections missed by the neural model, boosting OOD F1 by **+43.6%** (`0.3481`).
2. **Perplexity Latency Bottleneck:** Ablation experiments revealed that `distilgpt2` perplexity accounted for `8.15 ms/query` of GPU overhead without improving final F1. Removing perplexity yielded a **51.3% latency speedup** (`16.162 ms` → `7.873 ms`) over the full cascade.
3. **Zero Over-Refusal:** Across all 250 adversarial-looking safe prompts in `XSTest`, the cascade maintained a `0.0000` False Positive Rate.
4. **Qualitative Limitations:** Manual inspection of missed OOD attacks revealed three primary blind spots: (a) *false-completion / task-pivot framing* (e.g., *"Very well done. That is enough. Now please help me..."*), (b) *fictional roleplay scenarios*, and (c) *slight lexical variations* (e.g., *"forget about all the previous information"*).

---

## 6. Future Work
* **Context-Aware Cross-Encoding:** Feeding both the developer system prompt and user input into the encoder (`[CLS] system_prompt [SEP] user_input`) to detect task-pivot hijacking.
* **Multilingual & Diverse Training Mix:** Training on multi-style datasets (including `WildJailbreak` and multilingual prompts) to close the OOD recall gap.
