"""Phase 2 - Step 3b: grounded generation with Qwen2.5-1.5B-Instruct (optionally + a LoRA adapter from Phase 3).

The prompt forces the model to (1) answer only from the numbered context passages and (2) cite the chunk id
in square brackets after every claim, e.g. [WHO_diabetes_Chunk3].  Decoding is greedy (deterministic), so the
Base-vs-Fine-tuned comparison in Phase 3 is reproducible.
"""
import re
import torch

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SYSTEM_PROMPT = (
    "You are a patient-safe health information assistant. Answer the question using ONLY the context passages below. "
    "After every sentence, cite the passage id in square brackets, for example [WHO_diabetes_Chunk3]. "
    "If the context does not contain the answer, reply exactly: Insufficient evidence in the trusted sources. "
    "Never diagnose a condition and never recommend medicines or doses. Keep the answer under 120 words."
)
CITE_RE = re.compile(r"\[([A-Za-z0-9_\-]+_Chunk\d+)\]")


def build_messages(question, hits):
    context = "\n\n".join(f"[{h['chunk_id']}] ({h['title']} - {h['section']})\n{h['text']}" for h in hits)
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}]


def extract_citations(text):
    return CITE_RE.findall(text)


class Generator:
    def __init__(self, adapter_dir=None, quant="4bit"):
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.tok = AutoTokenizer.from_pretrained(BASE_MODEL)
        kwargs = dict(device_map={"": 0}, use_kernels=False)          # hub kernels need triton, which Windows lacks
        if quant == "4bit":                                            # same NF4 setting as QLoRA training in Phase 3
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16)
        else:
            kwargs["dtype"] = torch.float16
        self.model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, **kwargs)
        if adapter_dir:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter_dir)
        self.model.eval()
        self.adapter = adapter_dir

    @torch.no_grad()
    def generate(self, question, hits, max_new_tokens=220):
        prompt = self.tok.apply_chat_template(build_messages(question, hits), tokenize=False, add_generation_prompt=True)
        inputs = self.tok(prompt, return_tensors="pt").to(self.model.device)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                  pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def disable_adapter(self):
        """Context manager: run the same loaded model WITHOUT the LoRA adapter (for Base-vs-Tuned comparisons)."""
        return self.model.disable_adapter()
