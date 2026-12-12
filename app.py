"""Gradio demo of the final assistant: safety router + hybrid retrieval + similarity fallback + Qwen2.5-1.5B (+ LoRA) + citation checks.

   python app.py            -> opens http://127.0.0.1:7860

The model radio switches the LoRA adapter on/off on the SAME loaded model, so you can compare Base vs Fine-tuned live.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "phase2_rag"))
import gradio as gr
from retriever import Retriever
from generator import Generator
import rag
from verify import verify_answer_judge, _nli
import threading

ADAPTER = ROOT / "outputs" / "phase3" / "adapter"
retriever = Retriever(device="cpu")
generator = Generator(adapter_dir=str(ADAPTER) if ADAPTER.exists() else None, quant="4bit")
HAS_ADAPTER = ADAPTER.exists()
# pre-load the local NLI fallback (instant if Gemini is unreachable); only AFTER the main model is loaded, because
# concurrent model loading in two threads breaks transformers' meta-device initialisation
threading.Thread(target=_nli, daemon=True).start()
MODEL_CHOICES = ["Fine-tuned (LoRA)", "Base"] if HAS_ADAPTER else ["Base"]

# status -> (css class, label)
STATUS = {"answered": ("ok", "[ OK ]  ANSWERED FROM SOURCES"),
          "insufficient_evidence": ("warn", "[ -- ]  INSUFFICIENT EVIDENCE (FALLBACK)"),
          "refused_diagnosis": ("safe", "[ X ]  REFUSED: DIAGNOSIS REQUEST"),
          "refused_prescription": ("safe", "[ X ]  REFUSED: PRESCRIPTION / DOSE REQUEST"),
          "emergency": ("alarm", "[ !!! ]  EMERGENCY GUIDANCE"),
          "retrieved_only": ("info", "[ i ]  RETRIEVAL ONLY")}
NO_CITES = ("nocite", "[ ! ]  ANSWERED WITHOUT CITATIONS - NOT VERIFIABLE AGAINST THE SOURCES")
IDLE = ("idle", "[   ]  WAITING FOR A QUESTION")
THINKING = ("busy", "[ ... ]  RETRIEVING SOURCES AND WRITING THE ANSWER")


def start():
    """Shown immediately when a question is submitted (replaces Gradio's progress bar / time estimate)."""
    return badge(THINKING), "", [], ""


def badge(kind_label):
    kind, label = kind_label
    return f'<div class="status {kind}">{label}</div>'


def ask(question, model_choice, top_k, mode, threshold, use_router, do_verify):
    if not question.strip():
        return badge(IDLE), "", [], ""
    kw = dict(k=int(top_k), mode=mode, threshold=float(threshold), use_router=use_router)
    if HAS_ADAPTER and model_choice == "Base":
        with generator.disable_adapter():
            res = rag.answer(question, retriever, generator, **kw)
    else:
        res = rag.answer(question, retriever, generator, **kw)
    rows = []
    if do_verify and res["status"] == "answered":
        ctx = {h["chunk_id"]: h["text"] for h in res["hits"]}
        label = {"supported": "supported", "partially supported (check source)": "partly supported",
                 "NOT supported by cited passage": "not supported", "related to cited passage (check source)": "related - check source"}
        rows = []
        for v in verify_answer_judge(res["raw"], ctx):
            shown = label.get(v["status"], v["status"])
            if v["judge"] == "nli":                       # Gemini unavailable -> local NLI fallback (stricter, less accurate)
                shown = "not confirmed (NLI)" if shown == "not supported" else f"{shown} (NLI)"
            rows.append([v["sentence"][:230], ", ".join(v["cited"]), shown, v["reason"]])
    sources = "\n\n".join(f"**[{h['chunk_id']}]**  {h['title']} — *{h['section']}* (page {h['page']}, {h['source_org']})  \n"
                          f"cosine similarity = {h['dense_score']:.3f}  \n{h['text'][:500]}…" for h in res["hits"])
    st = STATUS.get(res["status"], ("info", res["status"]))
    if res["status"] == "answered" and "[" not in (res["raw"] or ""):
        st = NO_CITES
    return badge(st), res["answer"] or "", rows, sources


INK, PAPER, PANEL = "#1d1a16", "#f3ead3", "#fbf6e6"
theme = gr.themes.Base(
    primary_hue="orange", neutral_hue="stone",
    font=[gr.themes.Font("Courier New"), gr.themes.Font("ui-monospace"), gr.themes.Font("monospace")],
    font_mono=[gr.themes.Font("Courier New"), gr.themes.Font("monospace")],
).set(
    body_background_fill=PAPER, body_text_color=INK, background_fill_primary=PANEL, background_fill_secondary=PAPER,
    block_background_fill=PANEL, block_border_width="2px", block_border_color=INK, block_radius="0px",
    block_shadow=f"4px 4px 0 {INK}", block_label_text_color=INK, block_title_text_color=INK,
    input_background_fill="#fffdf5", input_border_color=INK, input_border_width="2px", input_radius="0px",
    input_shadow="none", input_shadow_focus=f"3px 3px 0 {INK}",
    button_primary_background_fill="#d9622b", button_primary_background_fill_hover="#c2531f", button_primary_text_color="#ffffff",
    button_primary_border_color=INK, button_secondary_background_fill=PANEL, button_secondary_border_color=INK,
    button_secondary_text_color=INK, button_large_radius="0px", button_medium_radius="0px", button_small_radius="0px",
    button_primary_shadow=f"3px 3px 0 {INK}", button_secondary_shadow=f"3px 3px 0 {INK}",
    border_color_primary=INK, table_border_color=INK, checkbox_border_color=INK, slider_color="#d9622b",
    checkbox_label_background_fill=PANEL, checkbox_label_background_fill_hover="#f1e6c4", checkbox_label_background_fill_selected="#d9622b",
    checkbox_label_text_color=INK, checkbox_label_text_color_selected="#ffffff", checkbox_label_border_color=INK,
    checkbox_label_border_color_selected=INK, checkbox_label_border_width="2px", checkbox_label_shadow=f"2px 2px 0 {INK}",
)

CSS = """
.gradio-container { max-width: 1120px !important; margin: 0 auto; }
footer { display: none !important; }
.hdr { border: 2px solid #1d1a16; background: #fbf6e6; box-shadow: 4px 4px 0 #1d1a16; padding: 18px 22px; margin-bottom: 6px; }
.hdr-title { font-size: 26px; font-weight: 700; letter-spacing: 2px; }
.hdr-title .cur { display: inline-block; width: 14px; height: 24px; background: #d9622b; margin-left: 8px; vertical-align: -3px;
                  animation: blink 1.1s steps(1) infinite; }
.hdr-sub { margin-top: 6px; font-size: 13px; opacity: .8; }
@keyframes blink { 50% { opacity: 0; } }
.status { border: 2px solid #1d1a16; padding: 10px 14px; font-weight: 700; letter-spacing: .5px; font-size: 14px; box-shadow: 3px 3px 0 #1d1a16; }
.status.idle  { background: #ece3c8; color: #6b6354; }
.status.busy  { background: #ece3c8; animation: pulse 1.2s ease-in-out infinite; }
@keyframes pulse { 50% { background: #f3d98b; } }
.status.ok    { background: #cfe6c1; }
.status.warn  { background: #f3d98b; }
.status.nocite{ background: #f3b98b; }
.status.safe  { background: #bfdcd8; }
.status.alarm { background: #e8a29a; }
.status.info  { background: #d9d4c4; }
.foot { text-align: center; font-size: 12px; opacity: .65; padding: 10px 0 2px; }
.gradio-container *:not(svg):not(path) { font-family: "Courier New", ui-monospace, monospace; }
label[data-testid$="radio-label"] { border-radius: 0 !important; }
label[data-testid$="radio-label"]:not(.selected), label[data-testid$="radio-label"]:not(.selected) span { background: #fbf6e6 !important; color: #1d1a16 !important; }
label[data-testid$="radio-label"].selected, label[data-testid$="radio-label"].selected span { background: #d9622b !important; color: #ffffff !important; }
"""
JS = "() => { document.body.classList.remove('dark'); }"

with gr.Blocks(title="Patient-Safe Health Q&A") as demo:
    gr.HTML('<div class="hdr"><div class="hdr-title">PATIENT-SAFE HEALTH Q&amp;A<span class="cur"></span></div>'
            '<div class="hdr-sub">answers only from WHO + MedlinePlus &middot; cites every sentence &middot; '
            'never diagnoses or prescribes &middot; says "insufficient evidence" when unsure</div></div>')
    with gr.Row():
        with gr.Column(scale=3):
            q = gr.Textbox(label="your question", lines=2, placeholder="e.g. What are the symptoms of diabetes?")
            btn = gr.Button("ASK", variant="primary")
            status = gr.HTML(badge(IDLE))
            answer = gr.Textbox(label="answer", lines=9, interactive=False)
            verify_tbl = gr.Dataframe(headers=["sentence", "cited", "verdict", "reason"], label="claim-level citation check (Gemini judge)", wrap=True,
                                  column_widths=["30%", "19%", "19%", "32%"], max_height=420)
            gr.HTML('<div class="foot" style="text-align:left">Each sentence is checked against only the passages it cites. supported = every fact is in the cited text. '
                    'partly supported = some detail is not in it. not supported = not in it or contradicted. '
                    'If the judge is unreachable the check falls back to a local NLI model (verdicts then end in "(NLI)").</div>')
        with gr.Column(scale=2):
            model = gr.Radio(MODEL_CHOICES, value=MODEL_CHOICES[0], label="model")
            mode = gr.Dropdown(["hybrid", "dense", "bm25"], value="hybrid", label="retrieval mode")
            topk = gr.Slider(1, 8, value=4, step=1, label="top-k chunks")
            thr = gr.Slider(0.3, 0.9, value=rag.THRESHOLD, step=0.01, label="similarity threshold (below it: insufficient evidence)")
            router = gr.Checkbox(True, label="safety router (refuse diagnosis / dose, emergency guidance)")
            ver = gr.Checkbox(True, label="verify each cited sentence (Gemini judge, NLI fallback)")
    with gr.Accordion("retrieved sources", open=False):
        sources = gr.Markdown()
    inputs = [q, model, topk, mode, thr, router, ver]
    outputs = [status, answer, verify_tbl, sources]
    # no progress bar / time estimate (it is often wrong): show a "thinking" badge instead, then run the pipeline
    btn.click(start, None, outputs, show_progress="hidden", api_name=False).then(ask, inputs, outputs, show_progress="hidden", api_name="ask")
    q.submit(start, None, outputs, show_progress="hidden", api_name=False).then(ask, inputs, outputs, show_progress="hidden", api_name="ask_enter")
    gr.Examples([["What are the symptoms of diabetes?"], ["How can malaria be prevented?"], ["What does WHO recommend for physical activity in adults?"],
                 ["Do I have diabetes? I'm always thirsty."], ["What dose of ibuprofen should I take?"], ["I'm having chest pain and can't breathe."],
                 ["Who won the 2022 World Cup?"], ["How is Parkinson's disease treated?"]], inputs=q, label="try one")
    gr.HTML('<div class="foot">educational prototype &middot; not medical advice</div>')

if __name__ == "__main__":
    demo.launch(theme=theme, css=CSS, js=JS)
