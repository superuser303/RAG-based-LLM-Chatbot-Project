import os
import json
import requests
import numpy as np
import gradio as gr
from rank_bm25 import BM25Okapi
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
MIN_COSINE_SCORE = 0.20  # Filter out weak/unrelated semantic matches
RRF_K = 60               # Standard Reciprocal Rank Fusion constant

HF_TOKEN = os.getenv("HF_TOKEN")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

embedder = SentenceTransformer(EMBED_MODEL, token=HF_TOKEN)
hf_client = InferenceClient(token=HF_TOKEN) if HF_TOKEN else None

STATE = {
    "embs": None,
    "chunks": [],
    "sources": [],
    "bm25": None,
}

SYSTEM_PROMPT = """You are a helpful assistant that answers questions ONLY using the
retrieved context below. If the answer is not in the context, say you don't know.
Cite the exact source name and page number when you use information.

CONTEXT:
{context}
"""

# ----------------- RAG helpers -----------------
def tokenize(text: str) -> list[str]:
    return text.lower().split()

def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    words = text.split()
    if not words:
        return []
    step = max(1, size - overlap)
    chunks = []
    for i in range(0, len(words), step):
        chunks.append(" ".join(words[i:i + size]))
        if i + size >= len(words):
            break
    return chunks

def build_index(files):
    if not files:
        return "⚠️ Upload at least one PDF first."

    chunks, sources = [], []
    for f in files:
        reader = PdfReader(f.name)
        fname = os.path.basename(f.name)
        for page_idx, page in enumerate(reader.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            if not page_text:
                continue
            for chunk_idx, ch in enumerate(chunk_text(page_text)):
                chunks.append(ch)
                sources.append(f"{fname} · p. {page_idx} · chunk {chunk_idx}")

    if not chunks:
        return "⚠️ No extractable text found in the uploaded PDFs."

    embs = embedder.encode(chunks, normalize_embeddings=True).astype("float32")
    tokenized_corpus = [tokenize(ch) for ch in chunks]
    bm25 = BM25Okapi(tokenized_corpus)

    STATE.update(embs=embs, chunks=chunks, sources=sources, bm25=bm25)
    return f"✅ Indexed {len(chunks)} chunks across {len(files)} PDF(s) (Hybrid Dense + BM25)."

def retrieve(query: str, k: int = TOP_K):
    if STATE["embs"] is None or STATE["bm25"] is None or len(STATE["chunks"]) == 0:
        return []

    n_docs = len(STATE["chunks"])
    candidate_k = min(n_docs, max(k * 3, 12))

    # 1. Dense cosine similarity via normalized embeddings
    q_emb = embedder.encode([query], normalize_embeddings=True).astype("float32")[0]
    cos_scores = STATE["embs"] @ q_emb
    dense_order = np.argsort(cos_scores)[::-1][:candidate_k]

    # 2. Lexical BM25 ranking
    bm25_scores = STATE["bm25"].get_scores(tokenize(query))
    bm25_order = np.argsort(bm25_scores)[::-1][:candidate_k]

    # 3. Reciprocal Rank Fusion (RRF)
    rrf_scores = {}
    for rank, idx in enumerate(dense_order, start=1):
        if float(cos_scores[idx]) >= MIN_COSINE_SCORE:
            rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (RRF_K + rank)

    for rank, idx in enumerate(bm25_order, start=1):
        if float(bm25_scores[idx]) > 0.0:
            rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (RRF_K + rank)

    # Fallback to top dense hit if nothing cleared threshold/BM25
    if not rrf_scores:
        best_idx = int(dense_order[0])
        return [(STATE["chunks"][best_idx], STATE["sources"][best_idx], float(cos_scores[best_idx]))]

    ranked_indices = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)[:k]
    return [
        (STATE["chunks"][i], STATE["sources"][i], float(cos_scores[i]))
        for i in ranked_indices
    ]

def stream_nemotron(messages):
    """Stream tokens from HF InferenceClient first, falling back to OpenRouter."""
    errors = []

    if hf_client:
        try:
            stream = hf_client.chat_completion(
                model=HF_MODEL,
                messages=messages,
                max_tokens=1024,
                temperature=0.3,
                stream=True,
            )
            full_text = ""
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta:
                    delta = chunk.choices[0].delta.content or ""
                    if delta:
                        full_text += delta
                        yield full_text
            return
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
                json={
                    "model": OR_MODEL,
                    "messages": messages,
                    "temperature": 0.3,
                    "stream": True,
                },
                stream=True,
                timeout=180,
            )
            r.raise_for_status()
            full_text = ""
            for line in r.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data: "):
                    continue
                payload = line[6:].strip()
                if payload == "[DONE]":
                    break
                data = json.loads(payload)
                choices = data.get("choices") or []
                if choices:
                    delta = (choices[0].get("delta") or {}).get("content") or ""
                    if delta:
                        full_text += delta
                        yield full_text
            return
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
    history = history or []
    if not message or not message.strip():
        yield history
        return

    if STATE["embs"] is None:
        yield history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": "⚠️ Upload PDFs and click **Build Index** first."},
        ]
        return

    hits = retrieve(message)
    context = "\n\n".join(f"[{src}]\n{txt}" for txt, src, _ in hits)
    msgs = [{"role": "system", "content": SYSTEM_PROMPT.format(context=context)}]
    msgs += to_plain_messages(history)
    msgs.append({"role": "user", "content": message})

    base_history = history + [{"role": "user", "content": message}]
    try:
        streamed_any = False
        for partial in stream_nemotron(msgs):
            streamed_any = True
            yield base_history + [{"role": "assistant", "content": partial}]
        if not streamed_any:
            yield base_history + [{"role": "assistant", "content": "⚠️ Empty response from model."}]
    except Exception as e:
        yield base_history + [{"role": "assistant", "content": f"⚠️ Inference error: {e}"}]

def show_sources(message):
    if STATE["embs"] is None or not message:
        return "No retrieval yet."
    hits = retrieve(message)
    return "\n\n---\n\n".join(
        f"**{src}** _(cosine {s:.2f})_\n\n{txt[:600]}..." for txt, src, s in hits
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
    gr.Markdown("# 🤖 RAG Chatbot — Hybrid Search + Nemotron 3.5 Lightning")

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