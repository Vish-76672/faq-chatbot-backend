import os
import re
import uuid
import json
from flask import Flask, request, jsonify
from flask_cors import CORS
import google.generativeai as genai
import pdfplumber
import docx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
CORS(app)

# --- Config ---
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY environment variable not set")

genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel("gemini-3-flash-preview")

# --- In-memory document store ---
# NOTE: this resets whenever the server restarts / cold-starts on Render's
# free tier. That's fine for a demo/portfolio tool but not for production —
# a real deployment would persist chunks + a proper vector index in a database.
DOCS = {}


# --- Text extraction ---
def extract_text_from_pdf(file_stream):
    text = ""
    with pdfplumber.open(file_stream) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text.strip()


def extract_text_from_docx(file_stream):
    document = docx.Document(file_stream)
    return "\n".join(p.text for p in document.paragraphs if p.text.strip())


def extract_text(file_storage):
    filename = file_storage.filename.lower()
    if filename.endswith(".pdf"):
        return extract_text_from_pdf(file_storage.stream)
    elif filename.endswith(".docx"):
        return extract_text_from_docx(file_storage.stream)
    elif filename.endswith(".txt"):
        return file_storage.stream.read().decode("utf-8", errors="ignore")
    else:
        raise ValueError("Unsupported file type. Upload PDF, DOCX, or TXT.")


# --- Chunking ---
def chunk_text(text, max_chars=600, overlap=100):
    """Split into paragraph-aware chunks of roughly max_chars, with slight overlap
    so an answer that straddles a chunk boundary doesn't get cut off."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks = []
    current = ""

    for para in paragraphs:
        if len(current) + len(para) <= max_chars:
            current += ("\n\n" if current else "") + para
        else:
            if current:
                chunks.append(current)
            # start new chunk, carry a small overlap from the end of the last one
            overlap_text = current[-overlap:] if current else ""
            current = (overlap_text + "\n\n" + para) if overlap_text else para

    if current:
        chunks.append(current)

    return chunks if chunks else [text[:max_chars]]


def build_document(doc_id, name, text):
    chunks = chunk_text(text)
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(chunks)
    DOCS[doc_id] = {
        "name": name,
        "chunks": chunks,
        "vectorizer": vectorizer,
        "matrix": matrix,
    }


def retrieve_chunks(doc_id, query, top_k=3):
    doc = DOCS.get(doc_id)
    if not doc:
        raise ValueError("Document not found. It may have expired after a server restart — try re-uploading.")

    query_vec = doc["vectorizer"].transform([query])
    scores = cosine_similarity(query_vec, doc["matrix"])[0]
    ranked_indices = scores.argsort()[::-1][:top_k]

    results = []
    for idx in ranked_indices:
        if scores[idx] > 0:  # skip completely irrelevant chunks
            results.append({"text": doc["chunks"][idx], "score": float(scores[idx]), "index": int(idx)})

    return results


# --- Gemini answer generation ---
def build_answer_prompt(question, context_chunks, chat_history):
    context_block = "\n\n---\n\n".join(
        f"[Source {i+1}]\n{c['text']}" for i, c in enumerate(context_chunks)
    )

    history_block = ""
    if chat_history:
        history_block = "\n".join(
            f"{'User' if h['role'] == 'user' else 'Assistant'}: {h['content']}"
            for h in chat_history[-6:]  # last few turns for continuity, not the whole thread
        )

    return f"""You are a helpful assistant for a business, answering customer questions using ONLY the
information provided in the context below. Do not use outside knowledge or make anything up.

If the answer is not contained in the context, say clearly that you don't have that information
and suggest the customer contact the business directly. Never invent policies, prices, hours, or facts.

Return ONLY valid JSON (no markdown fences, no preamble) with exactly these keys:
{{
  "answer": "your answer to the question, in a friendly, concise tone",
  "grounded": true or false (true if the answer came from the context, false if you had to say you don't know),
  "source_indices": [list of integers, which Source numbers above (1-indexed) support your answer; empty list if grounded is false]
}}

CONTEXT:
{context_block}

RECENT CONVERSATION:
{history_block}

CUSTOMER QUESTION:
{question}
"""


def call_gemini(prompt):
    response = model.generate_content(prompt)
    raw_text = response.text.strip()
    raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text)
    raw_text = re.sub(r"\s*```$", "", raw_text)
    return json.loads(raw_text)


# --- Sample business seed data (loaded at startup so demo works with zero upload) ---
SAMPLE_DOC_TEXT = """Cafe Luna - Business Information

About Us
Cafe Luna is a specialty coffee shop located in Indiranagar, Bengaluru. We opened in 2021 and
focus on single-origin coffee, house-made pastries, and a quiet workspace for remote workers.

Hours
Monday to Friday: 7:30 AM - 8:00 PM
Saturday and Sunday: 8:00 AM - 9:00 PM
We are closed on public holidays.

Menu Highlights
Espresso-based drinks: Americano, Cappuccino, Flat White, Cortado - prices range from INR 150 to INR 280.
Filter coffee: V60 pour-over and Aeropress, single-origin beans rotated monthly, INR 220 to INR 350.
Food: Croissants, banana bread, and a rotating daily quiche. All pastries are baked fresh every morning
and are not available after 6 PM.
We do not currently offer a full food menu or lunch service.

Wifi and Seating
Free wifi is available for all customers. There is no time limit on seating, but during peak hours
(12 PM - 3 PM on weekdays) we ask laptop users to be mindful of table space.

Payment
We accept UPI, all major credit and debit cards, and cash. We do not accept international cards
that are not chip-enabled.

Loyalty Program
Our loyalty card gives you a free drink after 8 purchases. Ask any staff member to start a card -
it's free to join and stamps do not expire.

Delivery
We are available on Swiggy and Zomato for delivery within a 4 km radius. Delivery is not available
for dine-in-only items like pour-over coffee, since quality degrades in transit.

Contact
For catering inquiries or large orders (10+ people), email hello@cafeluna.example or call the store
directly. We require 48 hours notice for catering orders.
"""

build_document("sample", "Cafe Luna (sample business)", SAMPLE_DOC_TEXT)


# --- Routes ---
@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/api/upload-doc", methods=["POST"])
def upload_doc():
    try:
        if "document" not in request.files:
            return jsonify({"error": "No document uploaded"}), 400

        doc_file = request.files["document"]
        text = extract_text(doc_file)

        if not text or len(text.strip()) < 20:
            return jsonify({"error": "Could not extract meaningful text from this file."}), 400

        doc_id = str(uuid.uuid4())
        build_document(doc_id, doc_file.filename, text)

        return jsonify({"doc_id": doc_id, "name": doc_file.filename, "chunk_count": len(DOCS[doc_id]["chunks"])})

    except ValueError as ve:
        return jsonify({"error": str(ve)}), 400
    except Exception as e:
        return jsonify({"error": f"Server error: {str(e)}"}), 500


@app.route("/api/chat", methods=["POST"])
def chat():
    try:
        data = request.get_json(force=True)
        doc_id = data.get("doc_id", "sample")
        question = (data.get("question") or "").strip()
        chat_history = data.get("history", [])

        if not question:
            return jsonify({"error": "Question is required"}), 400

        context_chunks = retrieve_chunks(doc_id, question, top_k=3)

        if not context_chunks:
            return jsonify({
                "answer": "I don't have information about that in this document. You may want to contact the business directly.",
                "grounded": False,
                "sources": [],
            })

        prompt = build_answer_prompt(question, context_chunks, chat_history)
        result = call_gemini(prompt)

        # map source_indices back to actual chunk text for the frontend to display as citations
        source_indices = result.get("source_indices", [])
        sources = []
        for i in source_indices:
            idx = i - 1  # 1-indexed in the prompt
            if 0 <= idx < len(context_chunks):
                sources.append(context_chunks[idx]["text"][:200])

        return jsonify({
            "answer": result.get("answer", ""),
            "grounded": result.get("grounded", False),
            "sources": sources,
        })

    except ValueError as ve:
        return jsonify({"error": str(ve)}), 400
    except json.JSONDecodeError:
        return jsonify({"error": "AI response could not be parsed. Please try again."}), 500
    except Exception as e:
        return jsonify({"error": f"Server error: {str(e)}"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
