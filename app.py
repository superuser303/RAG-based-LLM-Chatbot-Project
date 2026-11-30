import os
import requests
import numpy as np
import gradio as gr
from huggingface_hub import InferenceClient
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

# ----------------- Config -----------------
HF_MODEL = os.getenv("HF_CHAT_MODEL", "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16")
OR_MODEL = os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3.5-lightning:free")
OR_API_URL = "https://openrouter.ai/api/v1/chat/completions"

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 4

HF_TOKEN = os.getenv("HF_TOKEN")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

embedder = SentenceTransformer(EMBED_MODEL, token=HF_TOKEN)
hf_client = InferenceClient(token=HF_TOKEN) if HF_TOKEN else None
STATE = {"embs": None, "chunks": [], "sources": []}

SYSTEM_PROMPT = """You are a helpful assistant that answers questions ONLY using the
retrieved context below. If the answer is not in the context, say you don't know.
Cite the source name when you use information.

CONTEXT:
{context}
"""

# ----------------- RAG helpers -----------------
def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words = text.split()
    chunks, i = [], 0
    while i < len(words):
        chunks.append(" ".join(words[i:i + size]))
        i += size - overlap
    return chunks

def build_index(files):
    if not files:
        return "⚠️ Upload at least one PDF first."
    chunks, sources = [], []
    for f in files:
        reader = PdfReader(f.name)
        text = "\n".join(p.extract_text() or "" for p in reader.pages)
        for j, ch in enumerate(chunk_text(text)):
            chunks.append(ch)
            sources.append(f"{os.path.basename(f.name)} · chunk {j}")
    if not chunks:
        return "⚠️ No extractable text found in the uploaded PDFs."
    embs = embedder.encode(chunks, normalize_embeddings=True).astype("float32")
    STATE.update(embs=embs, chunks=chunks, sources=sources)
    return f"✅ Indexed {len(chunks)} chunks from {len(files)} file(s)."

def retrieve(query, k=TOP_K):
    if STATE["embs"] is None or len(STATE["chunks"]) == 0:
        return []
    q = embedder.encode([query], normalize_embeddings=True).astype("float32")[0]
    scores = STATE["embs"] @ q
    top_k = min(k, len(scores))
    top_idxs = np.argsort(scores)[::-1][:top_k]
    return [
        (STATE["chunks"][i], STATE["sources"][i], float(scores[i]))
        for i in top_idxs
    ]

def ask_nemotron(messages):
    """Try Hugging Face InferenceClient first, then fall back to OpenRouter."""
    errors = []

    if hf_client:
        try:
            resp = hf_client.chat_completion(
                model=HF_MODEL,
                messages=messages,
                max_tokens=1024,
                temperature=0.3,
            )
            return resp.choices[0].message.content
        except Exception as e:
            errors.append(f"HF ({HF_MODEL}): {e}")

    if OPENROUTER_API_KEY:
        try:
            r = requests.post(
                OR_API_URL,
                headers={
                    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={"model": OR_MODEL, "messages": messages, "temperature": 0.3},
                timeout=180,
            )
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        except Exception as e:
            errors.append(f"OpenRouter ({OR_MODEL}): {e}")

    if not errors:
        raise RuntimeError("Neither HF_TOKEN nor OPENROUTER_API_KEY is configured.")
    raise RuntimeError(" | ".join(errors))

# ----------------- Gradio handlers -----------------
def to_plain_messages(history):
    """Normalize Gradio 6 history into standard OpenAI-compatible dicts."""
    out = []
    for m in history or []:
        if isinstance(m, dict):
            content = m.get("content", "")
            if isinstance(content, list):
                content = "".join(
                    part.get("text", "") for part in content if isinstance(part, dict)
                )
            out.append({"role": m["role"], "content": str(content)})
        elif hasattr(m, "role"):
            out.append({"role": m.role, "content": str(m.content)})
    return out

def respond(message, history):
    if not message or not message.strip():
        return history
    if STATE["embs"] is None:
        return history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": "⚠️ Upload PDFs and click **Build Index** first."},
        ]
    hits = retrieve(message)
    context = "\n\n".join(f"[{src}]\n{txt}" for txt, src, _ in hits)
    msgs = [{"role": "system", "content": SYSTEM_PROMPT.format(context=context)}]
    msgs += to_plain_messages(history)
    msgs.append({"role": "user", "content": message})
    try:
        answer = ask_nemotron(msgs)
    except Exception as e:
        answer = f"⚠️ Inference error: {e}"
    return history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": answer},
    ]

def show_sources(message):
    if STATE["embs"] is None or not message:
        return "No retrieval yet."
    hits = retrieve(message)
    return "\n\n---\n\n".join(
        f"**{src}** _(score {s:.2f})_\n\n{txt[:600]}..." for txt, src, s in hits
    )

# ----------------- UI -----------------
status_parts = []
if HF_TOKEN:
    status_parts.append("✅ Primary: `HF_TOKEN` loaded")
if OPENROUTER_API_KEY:
    status_parts.append("✅ Fallback: `OPENROUTER_API_KEY` loaded")
api_status_text = (
    " · ".join(status_parts)
    if status_parts
    else "⚠️ Set `HF_TOKEN` and/or `OPENROUTER_API_KEY` before running."
)

with gr.Blocks(title="RAG Chatbot — Nemotron 3.5 Lightning") as demo:
    gr.Markdown("# 🤖 RAG Chatbot — Nemotron 3.5 Lightning (HF + OpenRouter Fallback)")

    with gr.Row():
        with gr.Column(scale=1):
            files = gr.File(file_types=[".pdf"], file_count="multiple", label="Knowledge base (PDFs)")
            api_status = gr.Markdown(api_status_text)
            build_btn = gr.Button("📚 Build Index", variant="primary")
            idx_status = gr.Markdown("No index built yet.")
        with gr.Column(scale=2):
            chat = gr.Chatbot(height=450, placeholder="Ask a question about your documents…")
            msg = gr.Textbox(label="Your question", placeholder="Ask anything about the uploaded docs…")
            with gr.Row():
                send = gr.Button("Send", variant="primary")
                clear = gr.Button("Clear chat")

    with gr.Accordion("🔍 Retrieved context (debug)", open=False):
        src_box = gr.Markdown()

    build_btn.click(build_index, inputs=files, outputs=idx_status)
    msg.submit(respond, [msg, chat], chat) \
        .then(show_sources, msg, src_box) \
        .then(lambda: "", None, msg)
    send.click(respond, [msg, chat], chat) \
        .then(show_sources, msg, src_box) \
        .then(lambda: "", None, msg)
    clear.click(lambda: [], None, chat)

if __name__ == "__main__":
    demo.launch()