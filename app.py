import os
import re
import json
import pickle
import time
from datetime import datetime

from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from pypdf import PdfReader

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from google import genai


# ============================================================
# CONFIGURATION
# ============================================================

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

if not GEMINI_API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY is missing. Please add it to your .env file."
    )

client = genai.Client(api_key=GEMINI_API_KEY)

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

UPLOAD_FOLDER = "uploads"
VECTOR_FOLDER = "vector_store"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(VECTOR_FOLDER, exist_ok=True)


# ============================================================
# GLOBAL RAG DATA
# ============================================================

documents = []
vectorizer = None
tfidf_matrix = None


# ============================================================
# TEXT CLEANING
# ============================================================

def clean_text(text):
    if not text:
        return ""

    text = text.replace("\x00", " ")

    text = re.sub(r"\s+", " ", text)

    return text.strip()


def normalize_text(text):
    text = text.lower()

    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ============================================================
# CHUNKING
# ============================================================

def split_into_chunks(text, chunk_size=500, overlap=100):
    """
    Split text into overlapping word chunks.

    Smaller chunks help retrieve the exact part of the
    document containing an answer.
    """

    words = text.split()

    if not words:
        return []

    chunks = []

    start = 0

    while start < len(words):

        end = min(start + chunk_size, len(words))

        chunk = " ".join(words[start:end]).strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(words):
            break

        start = end - overlap

    return chunks


# ============================================================
# PDF PROCESSING
# ============================================================

def process_pdf(filepath, filename):
    """
    Extract each PDF page separately.

    Page information is preserved so answers can later
    show the exact PDF page used.
    """

    reader = PdfReader(filepath)

    total_pages = len(reader.pages)

    extracted_documents = []

    for page_number, page in enumerate(reader.pages, start=1):

        try:
            raw_text = page.extract_text() or ""
        except Exception:
            raw_text = ""

        text = clean_text(raw_text)

        if not text:
            continue

        page_chunks = split_into_chunks(
            text,
            chunk_size=500,
            overlap=100
        )

        for chunk_number, chunk in enumerate(page_chunks, start=1):

            extracted_documents.append(
                {
                    "filename": filename,
                    "page": page_number,
                    "chunk": chunk_number,
                    "text": chunk,
                    "normalized": normalize_text(chunk)
                }
            )

    return extracted_documents, total_pages


# ============================================================
# BUILD LOCAL SEARCH INDEX
# ============================================================

def rebuild_index():
    global documents
    global vectorizer
    global tfidf_matrix

    documents = []

    pdf_files = [
        filename
        for filename in os.listdir(UPLOAD_FOLDER)
        if filename.lower().endswith(".pdf")
    ]

    for filename in pdf_files:

        filepath = os.path.join(UPLOAD_FOLDER, filename)

        try:

            extracted, _ = process_pdf(
                filepath,
                filename
            )

            documents.extend(extracted)

        except Exception as error:

            print(
                f"Could not process {filename}: {error}"
            )

    if not documents:

        vectorizer = None
        tfidf_matrix = None

        return

    texts = [
        item["normalized"]
        for item in documents
    ]

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        max_features=30000,
        sublinear_tf=True,
        min_df=1
    )

    tfidf_matrix = vectorizer.fit_transform(texts)

    save_index()


# ============================================================
# SAVE LOCAL INDEX
# ============================================================

def save_index():

    try:

        data = {
            "documents": documents,
            "vectorizer": vectorizer,
            "tfidf_matrix": tfidf_matrix
        }

        path = os.path.join(
            VECTOR_FOLDER,
            "rag_index.pkl"
        )

        with open(path, "wb") as file:
            pickle.dump(data, file)

    except Exception as error:

        print(
            f"Index save warning: {error}"
        )


# ============================================================
# LOAD LOCAL INDEX
# ============================================================

def load_index():

    global documents
    global vectorizer
    global tfidf_matrix

    path = os.path.join(
        VECTOR_FOLDER,
        "rag_index.pkl"
    )

    if not os.path.exists(path):

        rebuild_index()

        return

    try:

        with open(path, "rb") as file:

            data = pickle.load(file)

        documents = data.get(
            "documents",
            []
        )

        vectorizer = data.get(
            "vectorizer"
        )

        tfidf_matrix = data.get(
            "tfidf_matrix"
        )

        if not documents or vectorizer is None:

            rebuild_index()

    except Exception:

        rebuild_index()


# ============================================================
# KEYWORD EXTRACTION
# ============================================================

STOP_WORDS = {
    "what",
    "is",
    "are",
    "the",
    "a",
    "an",
    "of",
    "in",
    "on",
    "to",
    "for",
    "and",
    "or",
    "with",
    "from",
    "does",
    "do",
    "how",
    "why",
    "when",
    "where",
    "which",
    "who",
    "can",
    "could",
    "would",
    "should",
    "tell",
    "me",
    "about",
    "explain",
    "give",
    "list"
}


def get_keywords(question):

    words = normalize_text(question).split()

    keywords = [
        word
        for word in words
        if word not in STOP_WORDS and len(word) > 2
    ]

    return keywords


# ============================================================
# RETRIEVAL
# ============================================================

def retrieve_documents(question, top_k=8):

    if not documents or vectorizer is None:
        return []

    normalized_question = normalize_text(question)

    question_vector = vectorizer.transform(
        [normalized_question]
    )

    similarities = cosine_similarity(
        question_vector,
        tfidf_matrix
    )[0]

    keywords = get_keywords(question)

    scored = []

    for index, score in enumerate(similarities):

        document = documents[index]

        text_lower = document["normalized"]

        keyword_matches = 0

        for keyword in keywords:

            if keyword in text_lower:

                keyword_matches += 1

        # Small keyword boost.
        keyword_boost = (
            keyword_matches / max(len(keywords), 1)
        ) * 0.20

        final_score = float(score) + keyword_boost

        scored.append(
            {
                "index": index,
                "score": final_score
            }
        )

    scored.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    selected_indexes = []

    # --------------------------------------------------------
    # First retrieve strongest chunks
    # --------------------------------------------------------

    for item in scored[:top_k]:

        index = item["index"]

        if index not in selected_indexes:

            selected_indexes.append(index)

    # --------------------------------------------------------
    # Add neighboring chunks
    #
    # This is the important fix for answers that continue
    # into the next chunk.
    # --------------------------------------------------------

    expanded_indexes = set(
        selected_indexes
    )

    for index in selected_indexes:

        current = documents[index]

        filename = current["filename"]

        page = current["page"]

        chunk_number = current["chunk"]

        for other_index, other in enumerate(documents):

            if other["filename"] != filename:
                continue

            if other["page"] != page:
                continue

            difference = abs(
                other["chunk"] - chunk_number
            )

            if difference <= 1:

                expanded_indexes.add(
                    other_index
                )

    # --------------------------------------------------------
    # Add nearby pages if necessary
    # --------------------------------------------------------

    for index in selected_indexes:

        current = documents[index]

        filename = current["filename"]

        page = current["page"]

        for other_index, other in enumerate(documents):

            if other["filename"] != filename:
                continue

            page_difference = abs(
                other["page"] - page
            )

            if page_difference == 1:

                if len(expanded_indexes) < 14:

                    expanded_indexes.add(
                        other_index
                    )

    # --------------------------------------------------------
    # Create results
    # --------------------------------------------------------

    results = []

    for index in expanded_indexes:

        document = documents[index]

        original_score = similarities[index]

        results.append(
            {
                "filename": document["filename"],
                "page": document["page"],
                "chunk": document["chunk"],
                "text": document["text"],
                "score": float(original_score)
            }
        )

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:14]


# ============================================================
# CONTEXT CREATION
# ============================================================

def build_context(results):

    context_parts = []

    for number, result in enumerate(
        results,
        start=1
    ):

        context_parts.append(
            f"""
SOURCE {number}

Document: {result['filename']}
PDF Page: {result['page']}
Section/Chunk: {result['chunk']}

Content:
{result['text']}
"""
        )

    return "\n".join(
        context_parts
    )


# ============================================================
# GEMINI ANSWER
# ============================================================

def generate_answer(question, results):

    if not results:

        return (
            "I couldn't find relevant information "
            "in the uploaded documents."
        )

    context = build_context(results)

    prompt = f"""
You are an accurate document question-answering assistant.

Your job is to answer the user's question using the
uploaded document context.

IMPORTANT RULES:

1. Use the document context as your primary source.
2. Do not invent facts that are not supported by the documents.
3. If the answer is spread across multiple chunks,
   combine those chunks into one complete answer.
4. Pay special attention to lists, definitions,
   numbered points, examples, and explanations.
5. If a document says something like "five fundamental
   components", look through the supplied context for
   the actual five components before saying they are missing.
6. Do not stop after finding only the sentence that
   mentions the topic.
7. Give a complete answer when the evidence is available.
8. Use simple language.
9. If useful, use numbered lists or bullet points.
10. At the end, mention the PDF page numbers used.
11. If the documents genuinely do not contain the answer,
    clearly say that the information could not be found.
12. Never pretend that information exists when it does not.

USER QUESTION:

{question}

DOCUMENT CONTEXT:

{context}

Now provide the best complete answer supported by
the document context.
"""

    try:

        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt
        )

        answer = response.text

        if not answer:

            return (
                "I couldn't generate an answer "
                "from the uploaded documents."
            )

        return answer.strip()

    except Exception as error:

        print(
            f"Gemini error: {error}"
        )

        return (
            "I found relevant information in the document, "
            "but the AI answer service returned an error. "
            "Please try the question again."
        )


# ============================================================
# HOME PAGE
# ============================================================

@app.route("/")
def home():

    return render_template(
        "index.html"
    )


# ============================================================
# UPLOAD PDF
# ============================================================

@app.route(
    "/upload",
    methods=["POST"]
)
def upload_pdf():

    if "file" not in request.files:

        return jsonify(
            {
                "success": False,
                "error": "No PDF file was selected."
            }
        ), 400

    uploaded_file = request.files["file"]

    if uploaded_file.filename == "":

        return jsonify(
            {
                "success": False,
                "error": "Please select a PDF file."
            }
        ), 400

    filename = uploaded_file.filename

    if not filename.lower().endswith(".pdf"):

        return jsonify(
            {
                "success": False,
                "error": "Only PDF files are supported."
            }
        ), 400

    safe_filename = os.path.basename(
        filename
    )

    filepath = os.path.join(
        UPLOAD_FOLDER,
        safe_filename
    )

    try:

        uploaded_file.save(
            filepath
        )

        extracted_documents, total_pages = process_pdf(
            filepath,
            safe_filename
        )

        if not extracted_documents:

            os.remove(filepath)

            return jsonify(
                {
                    "success": False,
                    "error": (
                        "No readable text was found "
                        "inside this PDF."
                    )
                }
            ), 400

        # Rebuild index including all PDFs.
        rebuild_index()

        file_size = os.path.getsize(
            filepath
        )

        file_size_mb = round(
            file_size / (1024 * 1024),
            2
        )

        return jsonify(
            {
                "success": True,
                "filename": safe_filename,
                "pages": total_pages,
                "chunks": len(extracted_documents),
                "size": f"{file_size_mb} MB",
                "documents": len(
                    {
                        item["filename"]
                        for item in documents
                    }
                ),
                "message": (
                    "PDF uploaded and indexed successfully."
                )
            }
        )

    except Exception as error:

        print(
            f"Upload error: {error}"
        )

        return jsonify(
            {
                "success": False,
                "error": str(error)
            }
        ), 500


# ============================================================
# ASK QUESTION
# ============================================================

@app.route(
    "/ask",
    methods=["POST"]
)
def ask_question():

    data = request.get_json(
        silent=True
    )

    if not data:

        return jsonify(
            {
                "success": False,
                "error": "Invalid request."
            }
        ), 400

    question = data.get(
        "question",
        ""
    ).strip()

    if not question:

        return jsonify(
            {
                "success": False,
                "error": "Please enter a question."
            }
        ), 400

    if not documents:

        return jsonify(
            {
                "success": False,
                "error": (
                    "Please upload a PDF before asking "
                    "a question."
                )
            }
        ), 400

    start_time = time.time()

    results = retrieve_documents(
        question,
        top_k=8
    )

    answer = generate_answer(
        question,
        results
    )

    elapsed = round(
        time.time() - start_time,
        2
    )

    sources = []

    seen_sources = set()

    for result in results:

        key = (
            result["filename"],
            result["page"],
            result["chunk"]
        )

        if key in seen_sources:
            continue

        seen_sources.add(key)

        sources.append(
            {
                "filename": result["filename"],
                "page": result["page"],
                "chunk": result["chunk"],
                "snippet": result["text"][:500]
            }
        )

    return jsonify(
        {
            "success": True,
            "answer": answer,
            "sources": sources[:8],
            "response_time": elapsed,
            "timestamp": datetime.now().strftime(
                "%I:%M %p"
            )
        }
    )


# ============================================================
# CLEAR ALL DOCUMENTS
# ============================================================

@app.route(
    "/clear-documents",
    methods=["POST"]
)
def clear_documents():

    global documents
    global vectorizer
    global tfidf_matrix

    try:

        for filename in os.listdir(
            UPLOAD_FOLDER
        ):

            filepath = os.path.join(
                UPLOAD_FOLDER,
                filename
            )

            if os.path.isfile(filepath):

                os.remove(filepath)

        index_path = os.path.join(
            VECTOR_FOLDER,
            "rag_index.pkl"
        )

        if os.path.exists(index_path):

            os.remove(index_path)

        documents = []

        vectorizer = None

        tfidf_matrix = None

        return jsonify(
            {
                "success": True,
                "message": "All documents cleared."
            }
        )

    except Exception as error:

        return jsonify(
            {
                "success": False,
                "error": str(error)
            }
        ), 500


# ============================================================
# DOCUMENT INFORMATION
# ============================================================

@app.route(
    "/document-info",
    methods=["GET"]
)
def document_info():

    files = []

    for filename in os.listdir(
        UPLOAD_FOLDER
    ):

        if not filename.lower().endswith(".pdf"):
            continue

        filepath = os.path.join(
            UPLOAD_FOLDER,
            filename
        )

        try:

            reader = PdfReader(
                filepath
            )

            pages = len(
                reader.pages
            )

            size_mb = round(
                os.path.getsize(filepath)
                / (1024 * 1024),
                2
            )

            chunk_count = sum(
                1
                for item in documents
                if item["filename"] == filename
            )

            files.append(
                {
                    "filename": filename,
                    "pages": pages,
                    "chunks": chunk_count,
                    "size": f"{size_mb} MB"
                }
            )

        except Exception:
            continue

    return jsonify(
        {
            "success": True,
            "files": files,
            "total_documents": len(files),
            "total_chunks": len(documents)
        }
    )


# ============================================================
# ERROR HANDLERS
# ============================================================

@app.errorhandler(413)
def too_large(error):

    return jsonify(
        {
            "success": False,
            "error": (
                "File is too large. "
                "Maximum allowed size is 20 MB."
            )
        }
    ), 413


# ============================================================
# STARTUP
# ============================================================

load_index()


if __name__ == "__main__":

    print()
    print("=" * 60)
    print("AI RAG DOCUMENT CHATBOT")
    print("=" * 60)
    print(f"Gemini model: {GEMINI_MODEL}")
    print(
        f"Indexed chunks: {len(documents)}"
    )
    print(
        "Open: http://127.0.0.1:5000"
    )
    print("=" * 60)
    print()

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )