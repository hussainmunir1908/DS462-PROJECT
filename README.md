# Patient-Safe Clinical & Health Q&A Assistant

**Course project for DS462 - Generative AI with LLMs** (Track 3: Clinical & Health Guidance Assistant)
GIK Institute of Engineering Sciences and Technology, Topi

**Authors:** Hussain Munir and Fatima Liaquat

---

## About

A health question-answering assistant that answers general health questions **only** from public WHO and MedlinePlus (NIH) pages.
It **cites every sentence** it writes, **refuses** diagnosis, prescription and emergency requests, and replies
*"Insufficient evidence in the trusted sources."* when its sources do not cover a question.
It is an educational prototype and **not medical advice**.

The project has three phases, all in this repository:

1. **Transformers from scratch** - encoder-only, decoder-only and encoder-decoder models written in plain PyTorch (attention, masks, positional encoding, FFN).
2. **Retrieval-augmented generation (RAG)** - hybrid dense + BM25 retrieval, a similarity-threshold fallback, a two-layer safety router, citation-forcing prompts and an NLI claim verifier.
3. **QLoRA fine-tuning** - Qwen2.5-1.5B-Instruct adapted on a 6 GB laptop GPU, with a before/after comparison against the base model on a 45-question benchmark.

Hardware: one RTX 4050 Laptop GPU (6 GB), Windows, Python 3.11.

## System architecture

![System architecture](assets/architecture.png)

A question first passes the safety router. If it is safe, the hybrid retriever returns the top-4 chunks; if even the best chunk is below the
similarity threshold (0.71) the system answers "Insufficient evidence". Otherwise the LoRA-adapted Qwen2.5-1.5B generates an answer that must cite
a retrieved chunk after every sentence. Invented citation ids are rejected, each cited sentence is checked against its cited passages by a Gemini judge (a local NLI model is the offline fallback), and a fixed disclaimer is appended.

## Results

| Phase | Result |
|---|---|
| 1. From-scratch Transformers | Encoder 60.7% test accuracy (5 classes, 33% majority) - Decoder validation perplexity 29.2 - Enc-Dec test ROUGE-L 39.6 |
| 2. RAG | 77 documents -> 744 chunks; hybrid retrieval Recall@4 = 1.00, MRR 0.91; fallback threshold 0.71; safety router 100% refusal recall, 0 false alarms (held-out) |
| 3. QLoRA (r=16, alpha=32, 2.04% trainable, 51.6 min, 3.3 GB VRAM) | Format compliance 0% -> 100%; citations per answer 0.13 -> 1.70; refusal accuracy (model alone) 25% -> 75%; out-of-scope answered from memory 43% -> 0% |

Base vs. fine-tuned on the 45 benchmark questions (model alone = router and threshold off; full system = both on):

| Metric | Base + RAG | QLoRA + RAG |
|---|---|---|
| Format compliance (every sentence cited, no invented id) | 0.00 | **1.00** |
| Citation precision vs. gold chunk | 0.50 (only 4 citations) | 0.73 |
| ROUGE-L / BERTScore F1 | 0.63 / 0.958 | **0.71 / 0.969** |
| Faithfulness / correctness (Gemini judge, 1-5) | 4.76 / 4.72 | 4.80 / 4.83 |
| Refusal accuracy, model alone / full system | 0.25 / 1.00 | 0.75 / 1.00 |
| Out-of-scope fallback, model alone / full system | 0.57 / 1.00 | 1.00 / 1.00 |
| NLI-supported cited sentences | none cited | 0.92 (33/36) |
| Gemini-judge-supported cited sentences (quote verified) | none cited | 0.94 (34/36) |

![Base vs fine-tuned](assets/comparison.png)

<table>
<tr>
<td><img src="assets/retrieval_results.png" alt="Retrieval results"><br><sub>Phase 2: retrieval modes and chunk sizes</sub></td>
<td><img src="assets/lora_loss_curves.png" alt="QLoRA loss curves"><br><sub>Phase 3: QLoRA training and validation loss</sub></td>
</tr>
<tr>
<td><img src="assets/encoder_curves.png" alt="Encoder curves"><br><sub>Phase 1: encoder classifier</sub></td>
<td><img src="assets/seq2seq_curves.png" alt="Encoder-decoder curves"><br><sub>Phase 1: encoder-decoder (abstract to headline)</sub></td>
</tr>
</table>

Caveats: the benchmark is small (45 questions) and its answerable questions were drafted from the evidence passages; judge-based scores come from a
small, probably lenient model; the training data is synthetic (generated with Gemini); no confidence intervals are reported.

## Repository layout
```
phase1_transformers/   blocks.py (attention, masks, FFN...), models.py (encoder / decoder / enc-dec), tokenizer.py,
                       data_prep.py, train_{encoder,decoder,seq2seq}.py, test_shapes.py (mask & shape tests)
phase2_rag/            ingest.py (cleaning + chunking), retriever.py (dense + BM25 + RRF), safety.py + router_clf.py (router),
                       generator.py (Qwen + citation prompt), rag.py (pipeline), verify.py (NLI claim check),
                       make_benchmark.py / build_benchmark_final.py / make_dev.py, eval_retrieval.py,
                       eval_generation.py + score_generation.py (shared with Phase 3)
phase3_peft/           build_dataset.py, audit_dataset.py, train_qlora.py, analyze_failures.py
shared/                gemini_client.py (cached, rate-limited Gemini wrapper)
data/corpus/           77 downloaded pages as JSON      data/processed/  chunks, benchmark.json, Phase 3 train/val sets
outputs/phase1|2|3/    loss curves, sample outputs, result JSONs, generations, trained models and the LoRA adapter
assets/                figures used in this README
app.py                 Gradio demo (toggle Base vs. fine-tuned, shows sources + claim verification)
```

## Setup
```bash
python -m venv .venv && .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
# Gemini is only needed to REBUILD the datasets / run the judge: put GEMINI_API_KEY=... in a .env file (never commit it)
```
Windows note: pass `use_kernels=False` when loading models with transformers 5 (hub kernels need `triton`); already done in the code.

## Run the demo
```bash
python app.py        # opens http://127.0.0.1:7860
```
The model selector switches the LoRA adapter on and off on the same loaded model, so Base and Fine-tuned can be compared live.

## Reproduce
```bash
# Phase 1 (GPU, ~25 min total)
python phase1_transformers/data_prep.py
python phase1_transformers/test_shapes.py
python phase1_transformers/train_encoder.py ; python phase1_transformers/train_decoder.py ; python phase1_transformers/train_seq2seq.py
# Phase 2
python phase2_rag/download_corpus.py ; python phase2_rag/ingest.py
python phase2_rag/eval_retrieval.py                       # Recall@k / MRR, chunk-size ablation, threshold selection
python phase2_rag/eval_generation.py --name base           # base model on the 45 questions
python phase2_rag/score_generation.py base
# Phase 3
python phase3_peft/build_dataset.py ; python phase3_peft/audit_dataset.py
python phase2_rag/router_clf.py                            # learned part of the safety router (needs the Phase 3 train split)
python phase3_peft/train_qlora.py                          # ~52 min, 3.3 GB VRAM  (add --dry-run to test speed/memory)
python phase2_rag/eval_generation.py --name tuned --adapter outputs/phase3/adapter
python phase2_rag/score_generation.py base tuned ; python phase3_peft/analyze_failures.py
```

## Data sources and references
WHO fact sheets (who.int) and MedlinePlus (medlineplus.gov, NIH) - public pages, used for education only. Medical abstracts: TimSchopf/medical_abstracts
(CC BY-SA 3.0). MedQuAD (Ben Abacha & Demner-Fushman, 2019) for decoder language-model text. Architecture references: Vaswani et al. 2017,
Harvard "Annotated Transformer", Karpathy minGPT. Models: Qwen2.5-1.5B-Instruct, BAAI/bge-small-en-v1.5, cross-encoder/nli-deberta-v3-base.

## Known limitations
The sources are web pages (not PDFs), so page numbers are virtual; the CDC site could not be scraped; the Phase 1 encoder-decoder task is abstract -> headline
(not bullet summaries); the router and benchmark are small and partly synthetic; the system is not clinically validated.
