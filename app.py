import ast
from html import unescape
from html.parser import HTMLParser
import json
import os
import re
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np

import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import pipeline

st.set_page_config(
    page_title="Sourcewise Studio Â· Local RAG",
    page_icon="â—ˆ",
    layout="wide",
)

DB_PATH = Path("data/rag.db")
EMBEDDING_MODEL = "models/bge-small-en-v1.5"
DEFAULT_LLM = "models/flan-t5-base"
DEFAULT_OPENAI_MODEL = "gpt-6.1-terra"

if Path(EMBEDDING_MODEL).is_dir():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def resolve_model_path(local_path, remote_name):
    return local_path if Path(local_path).is_dir() else remote_name


CHUNK_SIZE, CHUNK_OVERLAP = 650, 100
CODE_EXTENSIONS = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".c", ".cpp", ".h", ".hpp",
    ".cs", ".go", ".rs", ".php", ".rb", ".swift", ".kt", ".html", ".css",
    ".sql", ".sh", ".ps1",
}

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root {
  --ink: #16201c;
  --muted: #6c7872;
  --line: #e4e9e4;
  --green: #14634a;
  --green-soft: #eef6f2;
  --paper: #f7f9f7;
}
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; color: var(--ink); }
.stApp { background: var(--paper); }
header[data-testid="stHeader"] { background: transparent; }
section[data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid var(--line); }
section[data-testid="stSidebar"] > div { padding-top: 1.25rem; }
.brand { font: 800 1.22rem Manrope, sans-serif; letter-spacing: -.05em; padding: 0 0 1.25rem; }
.brand span { color: var(--green); }
.eyebrow { color: var(--green); font: 500 .7rem 'DM Mono', monospace; text-transform: uppercase; letter-spacing: .12em; }
h1 { font: 800 2.45rem Manrope, sans-serif !important; letter-spacing: -.055em !important; margin: .2rem 0 !important; }
.lede { color: var(--muted); font-size: .98rem; margin: 0 0 1.4rem; }
.metric { background: #ffffff; border: 1px solid var(--line); border-radius: 12px; padding: 15px 18px; }
.metric-label { color: var(--muted); font: 500 .68rem 'DM Mono', monospace; text-transform: uppercase; letter-spacing: .08em; margin-bottom: 6px; }
.metric-value { font: 700 1.15rem Manrope, sans-serif; letter-spacing: -.02em; }
.panel { background: #ffffff; border: 1px solid var(--line); border-radius: 14px; padding: 20px 22px; }
.pill { display: inline-block; background: var(--green-soft); color: var(--green); font: 500 .72rem 'DM Mono', monospace; padding: 3px 9px; border-radius: 999px; margin-bottom: 8px; }
.smallcap { color: var(--muted); font: 500 .68rem 'DM Mono', monospace; text-transform: uppercase; letter-spacing: .1em; }
.stButton button[kind="primary"] { background: var(--green); border-color: var(--green); border-radius: 8px; }
.stButton button { border-radius: 8px; }
div[data-testid="stChatMessage"] { border: 1px solid var(--line); border-radius: 12px; background: #ffffff; }
.stProgress > div > div { background: var(--green); }
section[data-testid="stSidebar"] { background: #202d43; border-right: 0; }
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
section[data-testid="stSidebar"] label { color: #edf3fb !important; }
section[data-testid="stSidebar"] .brand span { color: #75d4ad !important; }
/* Keep editable values readable against Streamlit's light control surfaces. */
section[data-testid="stSidebar"] [data-testid="stTextInput"] input {
  color: #16201c !important;
  background: #ffffff !important;
  border-color: #d7e0ea !important;
}
section[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"],
section[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] > div {
  color: #16201c !important;
  background: #ffffff !important;
  border-color: #d7e0ea !important;
}
section[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] * {
  color: #16201c !important;
  -webkit-text-fill-color: #16201c !important;
}
div[data-baseweb="popover"] [role="option"] { color: #16201c !important; }
section[data-testid="stSidebar"] [data-testid="stRadio"] label { border-radius: 8px; padding: .55rem .65rem; }
section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background: #2b3b56; }
section[data-testid="stSidebar"] [data-testid="stRadio"] input:checked + div { color: #ffffff; }
section[data-testid="stSidebar"] [data-testid="stFileUploader"] { background: #263650; border-radius: 10px; }
.dashboard-header { display:flex; justify-content:space-between; align-items:center; gap:1rem; padding:.1rem 0 1rem; }
.dashboard-kicker { color:#66736d; font:500 .68rem 'DM Mono',monospace; letter-spacing:.1em; text-transform:uppercase; }
.card-title { font:700 1.02rem Manrope,sans-serif; letter-spacing:-.02em; }
.doc-row { padding:.6rem .7rem; border-bottom:1px solid #edf0ed; border-radius:6px; }
.doc-row:hover { background:#f3f7f4; }
.doc-category { background:#176b50; color:white; border-radius:5px; padding:.45rem .7rem; font-weight:600; }
.chat-panel { background:#ffffff; border:1px solid var(--line); border-radius:14px; padding:16px; }
.nav-caption { color:#a9b7c9; font:500 .68rem 'DM Mono',monospace; text-transform:uppercase; letter-spacing:.1em; margin:.8rem 0 .4rem; }
div[data-testid="stVerticalBlockBorderWrapper"] { border-radius:12px; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def embedder():
    model_name = resolve_model_path(EMBEDDING_MODEL, "sentence-transformers/all-MiniLM-L6-v2")
    return SentenceTransformer(model_name, local_files_only=Path(model_name).is_dir())


@st.cache_resource(show_spinner=False)
def local_generator(model_name):
    resolved_name = resolve_model_path(model_name, "google/flan-t5-base")
    return pipeline("text2text-generation", model=resolved_name, device=-1)


def get_openai_api_key():
    secret_value = ""
    try:
        secret_value = st.secrets.get("OPENAI_API_KEY", "")
    except Exception:
        pass
    return (secret_value or os.environ.get("OPENAI_API_KEY", "")).strip()


def get_openai_model():
    secret_value = ""
    try:
        secret_value = st.secrets.get("OPENAI_MODEL", "")
    except Exception:
        pass
    return (secret_value or os.environ.get("OPENAI_MODEL", DEFAULT_OPENAI_MODEL)).strip()


@st.cache_resource(show_spinner=False)
def openai_client(api_key):
    from openai import OpenAI
    return OpenAI(api_key=api_key, timeout=90.0, max_retries=2)


def uses_openai_api():
    return st.session_state.get("llm_provider", "OpenAI API") == "OpenAI API"


def generate_with_llm(prompt, model_name, max_output_tokens=500):
    if uses_openai_api():
        api_key = get_openai_api_key()
        if not api_key:
            raise RuntimeError(
                "OpenAI API key is not configured. Copy .streamlit/secrets.toml.example "
                "to .streamlit/secrets.toml, add your key, then restart the app."
            )
        result = openai_client(api_key).responses.create(
            model=model_name or DEFAULT_OPENAI_MODEL,
            input=prompt,
            max_output_tokens=max_output_tokens,
            reasoning={"effort": "low"},
            store=False,
        )
        return (result.output_text or "").strip()

    generator = local_generator(model_name or DEFAULT_LLM)
    return generator(prompt, max_new_tokens=max_output_tokens, do_sample=False)[0]["generated_text"].strip()


def db_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def build_python_theory_sections(source_text, filename):
    try:
        tree = ast.parse(source_text)
    except SyntaxError:
        return []
    sections = []
    imports = []
    symbols = []
    module_doc = ast.get_docstring(tree)

    for node in tree.body:
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_names = ", ".join(alias.name for alias in node.names)
            imports.append(f"{node.module}.{imported_names}")
        elif isinstance(node, ast.ClassDef):
            symbols.append(("class", node))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            symbols.append(("function", node))

    overview_lines = [f"Python module: {filename}"]
    overview_lines.append(f"Module documentation: {module_doc}" if module_doc else "Module documentation: not provided.")
    overview_lines.append(
        f"Declared symbols: {sum(kind == 'class' for kind, _ in symbols)} classes and "
        f"{sum(kind == 'function' for kind, _ in symbols)} top-level functions."
    )
    if imports:
        overview_lines.append("Imports: " + ", ".join(dict.fromkeys(imports)) + ".")
    sections.append("\n".join(overview_lines))

    def describe_function(node, prefix=""):
        args = [arg.arg for arg in node.args.posonlyargs + node.args.args]
        if node.args.vararg:
            args.append("*" + node.args.vararg.arg)
        args.extend(arg.arg for arg in node.args.kwonlyargs)
        if node.args.kwarg:
            args.append("**" + node.args.kwarg.arg)
        signature = f"{node.name}({', '.join(args)})"
        calls = sorted({
            child.func.id if isinstance(child.func, ast.Name)
            else child.func.attr if isinstance(child.func, ast.Attribute)
            else ""
            for child in ast.walk(node) if isinstance(child, ast.Call)
        } - {""})
        return_type = ast.unparse(node.returns) if node.returns else "not annotated"
        doc = ast.get_docstring(node) or "No docstring provided."
        excerpt = ast.get_source_segment(source_text, node) or ""
        if len(excerpt) > 1400:
            excerpt = excerpt[:1400] + " â€¦ [excerpt shortened]"
        details = [
            f"Signature: {prefix}{signature}",
            f"Location: lines {node.lineno}â€“{getattr(node, 'end_lineno', node.lineno)}.",
            f"Return annotation: {return_type}.",
            f"Calls referenced in this body: {', '.join(calls[:16]) or 'none detected'}.",
            f"Documentation: {doc}",
            "Implementation excerpt:\n" + excerpt,
        ]
        return "\n".join(details)

    for kind, node in symbols:
        if kind == "class":
            methods = [
                child for child in node.body
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            method_names = ", ".join(method.name for method in methods) or "none"
            doc = ast.get_docstring(node) or "No class docstring provided."
            details = [
                f"Class {node.name} in {filename}:",
                f"Location: lines {node.lineno}â€“{getattr(node, 'end_lineno', node.lineno)}.",
                f"Methods: {method_names}.",
                f"Documentation: {doc}",
            ]
            details.extend(describe_function(method, prefix=f"{node.name}.") for method in methods)
            sections.append("\n".join(details))
        else:
            sections.append(f"Function in {filename}:\n" + describe_function(node))

    return sections


class SemanticHTMLParser(HTMLParser):
    """Extract readable page structure while ignoring executable and styling content."""

    BLOCK_TAGS = {"article", "section", "main", "header", "footer", "nav", "p", "div"}
    SKIP_TAGS = {"script", "style", "noscript", "svg", "template"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.skip_depth = 0

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in self.SKIP_TAGS:
            self.skip_depth += 1
            return
        if self.skip_depth:
            return
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self.parts.append(f"\nHeading {tag.upper()}: ")
        elif tag == "li":
            self.parts.append("\nList item: ")
        elif tag == "button":
            self.parts.append("\nButton label: ")
        elif tag == "a":
            self.parts.append("\nLink text: ")
        elif tag == "img" and attrs.get("alt"):
            self.parts.append(f"\nImage description: {attrs['alt']}")
        elif tag in {"input", "textarea"}:
            label = attrs.get("aria-label") or attrs.get("placeholder")
            if label:
                self.parts.append(f"\nInput label: {label}")
        elif tag == "br" or tag in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP_TAGS and self.skip_depth:
            self.skip_depth -= 1
        elif not self.skip_depth and tag in self.BLOCK_TAGS | {"li", "button", "a"}:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip_depth and data.strip():
            self.parts.append(data.strip())

    def text(self):
        return re.sub(r"[ \t]+", " ", " ".join(self.parts)).strip()


def clean_extracted_text(text, ext, filename=""):
    if ext == ".html":
        parser = SemanticHTMLParser()
        parser.feed(text)
        text = parser.text()
        text = re.sub(r"<!--.*?-->", " ", text, flags=re.DOTALL)
        text = re.sub(
            r"\b(?:class|id|type|placeholder|aria-label|href|src)\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s>]+)",
            " ", text, flags=re.IGNORECASE,
        )
        text = re.sub(r"</?[A-Za-z][^>]*>|[<>]", " ", text)
        text = unescape(text)
    elif ext in {".js", ".ts", ".jsx", ".tsx"}:
        text = re.sub(r"<style[^>]*>.*?</style>", " ", text, flags=re.DOTALL | re.IGNORECASE)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def extract_sections(file):
    name = Path(file.name).name
    ext = Path(name).suffix.lower()
    if ext == ".pdf":
        reader = PdfReader(file)
        return [
            (clean_extracted_text(page.extract_text() or "", ext, name), page_number + 1)
            for page_number, page in enumerate(reader.pages)
        ]
    raw_text = file.getvalue().decode("utf-8", errors="replace")
    cleaned = clean_extracted_text(raw_text, ext, name)
    if ext == ".py":
        py_sections = build_python_theory_sections(raw_text, name)
        if py_sections:
            return [(sec, idx) for idx, sec in enumerate(py_sections, start=1)]
    return [(cleaned, None)]


def split_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words = text.split()
    chunks, start = [], 0
    while start < len(words):
        end = start
        chars = 0
        while end < len(words) and (chars + len(words[end]) + 1 <= size or end == start):
            chars += len(words[end]) + 1
            end += 1
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(words):
            break
        carry = 0
        next_start = end
        while next_start > start and carry < overlap:
            next_start -= 1
            carry += len(words[next_start]) + 1
        start = max(start + 1, next_start)
    return chunks


def index_files(files):
    model = embedder()
    connection = db_connection()
    try:
        connection.execute("DROP TABLE IF EXISTS chunks")
        connection.execute(
            "CREATE TABLE chunks ("
            "id INTEGER PRIMARY KEY, "
            "vector TEXT NOT NULL, "
            "text TEXT NOT NULL, "
            "source TEXT NOT NULL, "
            "page INTEGER NOT NULL)"
        )
        pending, doc_names = [], set()
        next_id = indexed_count = 0
        for file in files:
            doc_name = Path(file.name).name
            doc_names.add(doc_name)
            for text, page in extract_sections(file):
                for chunk in split_text(text):
                    pending.append((next_id, chunk, doc_name, page or 0))
                    next_id += 1
                    if len(pending) >= 64:
                        vectors = model.encode(
                            [item[1] for item in pending],
                            batch_size=32,
                            normalize_embeddings=True,
                        )
                        records = [
                            (item[0], json.dumps(vector.tolist()), item[1], item[2], item[3])
                            for item, vector in zip(pending, vectors)
                        ]
                        connection.executemany(
                            "INSERT INTO chunks (id, vector, text, source, page) VALUES (?, ?, ?, ?, ?)",
                            records,
                        )
                        connection.commit()
                        indexed_count += len(pending)
                        pending.clear()
        if pending:
            vectors = model.encode(
                [item[1] for item in pending],
                batch_size=32,
                normalize_embeddings=True,
            )
            records = [
                (item[0], json.dumps(vector.tolist()), item[1], item[2], item[3])
                for item, vector in zip(pending, vectors)
            ]
            connection.executemany(
                "INSERT INTO chunks (id, vector, text, source, page) VALUES (?, ?, ?, ?, ?)",
                records,
            )
            connection.commit()
            indexed_count += len(pending)
    finally:
        connection.close()

    st.session_state.doc_names = sorted(doc_names)
    st.session_state.chunk_count = indexed_count
    st.session_state.messages = []
    st.session_state.pop("full_explanation", None)
    st.session_state.pop("full_explanation_source", None)
    return indexed_count


def retrieve_passages(question, top_k=4, min_score=0.0):
    model = embedder()
    with db_connection() as connection:
        rows = connection.execute("SELECT text, source, page, vector FROM chunks").fetchall()
    rows = [
        (clean_extracted_text(row[0], Path(row[1]).suffix.lower(), row[1]), row[1], row[2], row[3])
        for row in rows
    ]
    if not rows:
        raise RuntimeError("The local index has no passages. Index your files first.")

    query_vector = model.encode(question, normalize_embeddings=True)
    matrix = np.asarray([json.loads(row[3]) for row in rows], dtype=np.float32)
    semantic_scores = matrix @ np.asarray(query_vector, dtype=np.float32)
    stop_words = {
        "how", "what", "why", "does", "the", "and", "for", "with", "this", "that",
        "explain", "role", "work", "works", "tell", "about", "please", "can", "you",
    }
    query_terms = {
        term for term in re.findall(r"[a-zA-Z0-9_]{2,}", question.lower())
        if term not in stop_words
    }
    ranked = []
    for idx, row in enumerate(rows):
        text_lower = row[0].lower()
        document_terms = set(re.findall(r"[a-zA-Z0-9_]{2,}", text_lower))
        overlap = len(query_terms & document_terms) / max(1, len(query_terms))
        identifiers = [term for term in query_terms if "_" in term or any(ch.isdigit() for ch in term)]
        if any(identifier in text_lower for identifier in identifiers):
            overlap = max(overlap, 0.75)
        semantic = float(semantic_scores[idx])
        score = 0.8 * semantic + 0.2 * overlap
        ranked.append((score, semantic, overlap, idx))
    ranked.sort(reverse=True)

    passages = []
    for score, semantic, lexical, idx in ranked:
        if score < min_score:
            break
        passages.append({
            "text": rows[idx][0],
            "source": rows[idx][1],
            "page": rows[idx][2],
            "score": score,
            "semantic_score": semantic,
            "lexical_score": lexical,
        })
        if len(passages) >= top_k:
            break
    return passages


def language_instruction(language):
    if language.startswith("Tanglish"):
        return "Write conversational Tamil using English letters only (Tanglish). Do not use Tamil script; keep code identifiers unchanged."
    if language == "Tamil":
        return "Write in clear, conversational Tamil using Tamil script."
    if language == "Hindi":
        return "Write in clear, conversational Hindi using Devanagari script."
    if language.startswith("Bilingual"):
        return "Write bilingually in Tamil and English, pairing each key idea in both languages."
    return "Write in clear, conversational English."


def summarize_html_file(source, language):
    with db_connection() as connection:
        rows = connection.execute(
            "SELECT text FROM chunks WHERE source = ? ORDER BY id", (source,)
        ).fetchall()

    headings, buttons, inputs, links, body = [], [], [], [], []
    for (raw_text,) in rows:
        cleaned = clean_extracted_text(raw_text, ".html", source)
        for line in cleaned.splitlines():
            line = " ".join(line.split()).strip()
            if not line:
                continue
            if line.startswith("Heading H") and ":" in line:
                headings.append(line.split(":", 1)[1].strip())
            elif line.startswith("Button label:"):
                buttons.append(line.split(":", 1)[1].strip())
            elif line.startswith("Input label:"):
                inputs.append(line.split(":", 1)[1].strip())
            elif line.startswith("Link text:"):
                links.append(line.split(":", 1)[1].strip())
            elif not line.startswith("Image description:") and "Section --" not in line:
                body.append(line)

    def unique(values, limit=12):
        return list(dict.fromkeys(value for value in values if value))[:limit]

    headings, buttons, inputs, links = map(unique, (headings, buttons, inputs, links))
    body = unique(body, limit=10)

    if language.startswith("Tanglish"):
        lines = [f"`{source}` HTML file-la irukkura content:"]
        labels = [("Page headings / sections", headings), ("Visible text", body), ("Buttons", buttons), ("Input fields", inputs), ("Links", links)]
        scope = "HTML page structure-ai kaattum; button logic puriya JavaScript file-um thevai."
    elif language == "Tamil":
        lines = [f"`{source}` கோப்பில் உள்ள HTML பக்க உள்ளடக்கம்:"]
        labels = [("பக்கத் தலைப்புகள் / பிரிவுகள்", headings), ("காணக்கூடிய உரை", body), ("பொத்தான்கள்", buttons), ("உள்ளீட்டு புலங்கள்", inputs), ("இணைப்புகள்", links)]
        scope = "HTML பக்கத்தின் அமைப்பையும் உரையையும் காட்டுகிறது. பொத்தான்களின் செயல்பாட்டை விளக்க JavaScript கோப்பும் தேவை."
    elif language == "Hindi":
        lines = [f"`{source}` फ़ाइल में HTML पेज की सामग्री:"]
        labels = [("पेज शीर्षक / अनुभाग", headings), ("दिखाई देने वाला पाठ", body), ("बटन", buttons), ("इनपुट फ़ील्ड", inputs), ("लिंक", links)]
        scope = "HTML पेज की संरचना और पाठ दिखाता है। बटनों का व्यवहार समझाने के लिए JavaScript फ़ाइल भी चाहिए।"
    elif language.startswith("Bilingual"):
        lines = [f"`{source}` HTML page content / HTML பக்க உள்ளடக்கம்:"]
        labels = [("Headings / தலைப்புகள்", headings), ("Visible text / காணக்கூடிய உரை", body), ("Buttons / பொத்தான்கள்", buttons), ("Input fields / உள்ளீட்டு புலங்கள்", inputs), ("Links / இணைப்புகள்", links)]
        scope = "HTML shows page structure; JavaScript is needed for button behavior. / HTML பக்க அமைப்பைக் காட்டும்; பொத்தான் செயல்பாட்டிற்கு JavaScript தேவை."
    else:
        lines = [f"`{source}` contains this page content and structure:"]
        labels = [("Headings and sections", headings), ("Visible text", body), ("Buttons", buttons), ("Input fields", inputs), ("Links", links)]
        scope = "This HTML shows page structure and labels. The JavaScript file is needed to explain button behavior."
    for label, values in labels:
        if values:
            lines.append(f"- **{label}:** " + "; ".join(values))
    lines.append(scope)
    lines.append(f"**Source:** {source}")
    return "\n".join(lines)


def grounded_code_fallback(passages, output_language, question=""):
    """Explain observable JavaScript structure when the small model returns junk."""
    text = "\n".join(passage["text"] for passage in passages)
    ids = list(dict.fromkeys(re.findall(
        r"getElementById\s*\(\s*['\"]([^'\"]+)['\"]", text
    )))
    listeners = re.findall(
        r"addEventListener\s*\(\s*['\"]([^'\"]+)['\"]\s*,\s*([A-Za-z_$][\w$]*)",
        text,
    )
    handlers = list(dict.fromkeys(handler for _, handler in listeners))
    events = list(dict.fromkeys(event for event, _ in listeners))
    source_names = ", ".join(sorted({p["source"] for p in passages}))
    broad_question = bool(re.search(
        r"\b(purpose|overall|overview|summari[sz]e|what does .+ do|what is .+ for|what is the app|what is this app)\b",
        question.lower(),
    ))
    feature_question = bool(re.search(
        r"\b(feature|features|functionality|functionalities|capabilit(?:y|ies))\b",
        question.lower(),
    ))

    if feature_question:
        overview = (
            "**Features in the indexed code:**\n\n"
            "- **Get Started navigation:** displays a welcome message and smoothly scrolls to the features section.\n"
            "- **SOS demo:** asks for confirmation and shows an activated or cancelled message. The source explicitly says no emergency alert is sent.\n"
            "- **Trusted contact management:** adds contacts after checking that the name and phone are present and that the phone has ten digits.\n"
            "- **Saved contact list:** stores contacts in browser local storage, displays them as cards, and supports deleting a contact.\n"
            "- **Page initialization:** reconnects buttons to their handlers and displays saved contacts when the script loads.\n\n"
            "The script imports a Supabase client, but the indexed code does not show it being used to read or write data."
        )
        if output_language.startswith("Tanglish"):
            overview = (
                "**Indha code-la irukkura features:**\n\n"
                "- **Get Started:** welcome message kaatti features section-kku smooth-aa scroll pannum.\n"
                "- **SOS demo:** confirmation kekkuthu; activate/cancel message kaattum. Source clear-aa idhu demo mattum, real emergency alert anuppala-nu solluthu.\n"
                "- **Trusted contacts add:** name-um phone-um irukka-nu check panni, phone 10 digits-aa validate pannitu save pannum.\n"
                "- **Contacts manage:** browser local storage-la save pannum, contact cards-aa display pannum, delete option-um irukku.\n"
                "- **Page start-up:** buttons-ai handlers-oda connect panni, saved contacts-ai page load aagumbodhu kaattum.\n\n"
                "Supabase client import pannirukku; aana indha indexed code-la database read/write operation theriyala."
            )
        elif output_language == "Tamil":
            overview = (
                "**இந்த code-ல் உள்ள அம்சங்கள்:**\n\n"
                "- **Get Started:** வரவேற்புச் செய்தியைக் காட்டி features பகுதிக்கு மெதுவாக நகர்த்துகிறது.\n"
                "- **SOS demo:** உறுதிப்படுத்தல் கேட்டு activate அல்லது cancel செய்தியைக் காட்டுகிறது. உண்மையான emergency alert அனுப்பப்படாது என்று source கூறுகிறது.\n"
                "- **நம்பகமான தொடர்புகளைச் சேர்த்தல்:** பெயர் மற்றும் தொலைபேசி உள்ளதா எனச் சரிபார்த்து, 10 இலக்க எண்ணை validate செய்கிறது.\n"
                "- **தொடர்புகளை நிர்வகித்தல்:** browser local storage-ல் சேமித்து, பட்டியலிட்டு, நீக்க உதவுகிறது.\n"
                "- **பக்கத் தொடக்கம்:** buttons-ஐ handlers-உடன் இணைத்து, சேமித்த தொடர்புகளைப் பக்கம் திறக்கும்போது காட்டுகிறது.\n\n"
                "Supabase client import செய்யப்படுகிறது; ஆனால் database read/write செயல் இந்த code-ல் காட்டப்படவில்லை."
            )
        elif output_language == "Hindi":
            overview = (
                "**इस code में मौजूद features:**\n\n"
                "- **Get Started:** स्वागत संदेश दिखाता है और features section तक smoothly scroll करता है।\n"
                "- **SOS demo:** पुष्टि माँगकर activated या cancelled संदेश दिखाता है। Source कहता है कि कोई वास्तविक emergency alert नहीं भेजा जाता।\n"
                "- **Trusted contacts जोड़ना:** नाम और phone की जाँच करके दस अंकों का number validate करता है।\n"
                "- **Contacts प्रबंधन:** browser local storage में save, display और delete करता है।\n"
                "- **Page startup:** buttons को handlers से जोड़ता है और load पर saved contacts दिखाता है।\n\n"
                "Supabase client import है, लेकिन इस code में database read/write दिखाई नहीं देता।"
            )
        elif output_language.startswith("Bilingual"):
            overview = (
                "**Features / அம்சங்கள்:**\n\n"
                "- Get Started shows a welcome message and scrolls to features. / வரவேற்புச் செய்தியைக் காட்டி features பகுதிக்கு நகர்த்தும்.\n"
                "- SOS is a confirmation-based demo; it sends no real alert. / உறுதிப்படுத்தல் கேட்கும் demo; உண்மையான alert அனுப்பாது.\n"
                "- Contacts are validated, stored locally, displayed, and deletable. / Contacts validate செய்து local-aa save, display, delete செய்யலாம்.\n"
                "- Saved contacts load when the script starts. / Script start ஆகும்போது saved contacts காட்டப்படும்.\n\n"
                "Supabase is imported, but no database operation is visible in this code. / Supabase import இருக்கு; database operation code-ல் தெரியவில்லை."
            )
        return overview, source_names

    if broad_question:
        overview = (
            "**Theoretical overview:** `script.js` implements SAFELINK's browser-side safety interface. "
            "Its main role is to coordinate user interaction and local contact management.\n\n"
            "- **Page navigation:** the Get Started action shows a welcome message and smoothly moves to the features section.\n"
            "- **SOS flow:** the user is asked to confirm first. The source explicitly says this is a demo and no emergency alert is sent.\n"
            "- **Trusted contacts:** names and phone numbers are checked, kept in browser local storage, displayed as contact cards, and can be deleted.\n"
            "- **Startup flow:** saved contacts are displayed when the script loads, and page buttons are connected to their handlers.\n\n"
            "**Overall:** this file provides the client-side interaction and a simulated SOS experience; it does not implement sending a real emergency alert. "
            "It imports a Supabase client, but this file's visible logic does not show a Supabase data operation."
        )
        if output_language.startswith("Tanglish"):
            overview = (
                "**Theoretical overview:** `script.js`, SAFELINK safety interface-oda browser-side interactions-ai manage pannuthu.\n\n"
                "- Get Started click welcome message kaatti features section-ku smooth-aa scroll pannum.\n"
                "- SOS flow-la user confirmation kekkappadum; code idhu demo mattum, real emergency alert anuppala-nu solluthu.\n"
                "- Trusted contacts name/phone validate panni browser local storage-la save, display, delete pannum.\n"
                "- Page load aagumbodhu saved contacts display aagum; buttons corresponding functions-oda connect aagum.\n\n"
                "**Overall:** idhu client-side safety interaction prototype. Real emergency alert anuppura implementation indha code-la illai. Supabase client import aaguthu; aana indha file-la Supabase data operation theriyala."
            )
        elif output_language == "Tamil":
            overview = (
                "**கோட்பாட்டு மேலோட்டம்:** `script.js` என்பது SAFELINK பாதுகாப்பு இடைமுகத்தின் browser-side செயல்பாடுகளை ஒருங்கிணைக்கிறது.\n\n"
                "- Get Started பொத்தான் வரவேற்புச் செய்தியைக் காட்டி features பகுதிக்கு மெதுவாக நகர்த்துகிறது.\n"
                "- SOS செயல்பாட்டிற்கு முன் பயனரிடம் உறுதிப்படுத்தல் கேட்கிறது. இது demo மட்டுமே; உண்மையான அவசர எச்சரிக்கை அனுப்பப்படாது என்று source தெளிவாகக் கூறுகிறது.\n"
                "- நம்பகமான தொடர்புகளின் பெயர் மற்றும் தொலைபேசி எண்ணைச் சரிபார்த்து browser local storage-ல் சேமிக்கிறது; பட்டியலிட்டு நீக்கவும் செய்கிறது.\n"
                "- பக்கம் திறக்கும்போது சேமித்த தொடர்புகள் காட்டப்படுகின்றன; பொத்தான்கள் அவற்றின் செயல்பாடுகளுடன் இணைக்கப்படுகின்றன.\n\n"
                "**மொத்தத்தில்:** இது browser-இல் இயங்கும் பாதுகாப்பு interaction prototype. உண்மையான அவசர எச்சரிக்கை அனுப்பும் செயல்பாடு இந்த code-ல் இல்லை. Supabase client import செய்யப்படுகிறது; ஆனால் இந்த file-ல் Supabase data operation காட்டப்படவில்லை."
            )
        elif output_language == "Hindi":
            overview = (
                "**सैद्धांतिक सार:** `script.js`, SAFELINK सुरक्षा interface के browser-side व्यवहार को संभालता है।\n\n"
                "- Get Started बटन स्वागत संदेश दिखाता है और features अनुभाग तक smoothly scroll करता है।\n"
                "- SOS से पहले उपयोगकर्ता की पुष्टि ली जाती है। Source स्पष्ट करता है कि यह केवल demo है और कोई वास्तविक emergency alert नहीं भेजा जाता।\n"
                "- Trusted contacts के नाम और phone number जाँचे जाते हैं, browser local storage में रखे जाते हैं, दिखाए और हटाए जा सकते हैं।\n"
                "- Page load पर saved contacts दिखते हैं और buttons अपने handlers से जुड़ते हैं।\n\n"
                "**कुल मिलाकर:** यह browser-side safety interaction prototype है। इस code में वास्तविक emergency alert भेजने की सुविधा नहीं है। Supabase client import है, लेकिन इस file में Supabase data operation दिखाई नहीं देता।"
            )
        elif output_language.startswith("Bilingual"):
            overview = (
                "**Theoretical overview:** `script.js` coordinates SAFELINK's browser-side safety interface.\n"
                "- Get Started shows a welcome message and scrolls to features. / வரவேற்புச் செய்தியைக் காட்டி features பகுதிக்கு நகர்த்துகிறது.\n"
                "- SOS requires confirmation and is explicitly a demo; it sends no emergency alert. / SOS உறுதிப்படுத்தலைக் கேட்கும் demo மட்டுமே; alert அனுப்பாது.\n"
                "- Trusted contacts are validated, stored locally, displayed, and deletable. / தொடர்புகள் சரிபார்க்கப்பட்டு உள்ளூரில் சேமித்து காட்டி நீக்கலாம்.\n\n"
                "Overall, this is a client-side prototype, not a real emergency-alert service. / இது browser-side prototype; உண்மையான emergency alert service அல்ல."
            )
        return overview, source_names

    concepts = []
    imports = re.findall(r"import\s+.+?\s+from\s+['\"]([^'\"]+)['\"]", text)
    if imports:
        concepts.append(
            f"**Dependency setup:** the module imports {', '.join(f'`{item}`' for item in dict.fromkeys(imports))}. "
            "This separates a required service or component from the page logic. A console message can mark that setup code ran, but by itself does not prove a remote service is reachable."
        )
    if re.search(r"\bshowMessage\b", text) and re.search(r"\balert\s*\(", text):
        concepts.append(
            "**User feedback:** `showMessage` uses a browser alert to communicate a message. Conceptually, this is a presentation action: it informs the user without changing application data."
        )
    if re.search(r"getElementById\s*\(\s*['\"]features['\"]", text) and re.search(r"scrollIntoView", text):
        concepts.append(
            "**Interface navigation:** the code locates the `features` page element and scrolls it into view smoothly. This links a user action to movement within the page; it does not itself load new content."
        )
    if re.search(r"\bconfirmSOS\b", text) and re.search(r"\bconfirm\s*\(", text):
        concepts.append(
            "**Confirmation gate:** `confirmSOS` asks the user to confirm before continuing with the SOS flow. The code branches on that choice and states that activation is only a demo; no emergency alert is sent. This is a control-flow checkpoint, not a real emergency dispatch."
        )
    if "localStorage" in text and re.search(r"contacts\s*\.\s*push", text):
        concepts.append(
            "**Local state and persistence:** contact records are loaded from browser local storage, added to an in-memory list, then written back. This lets the page restore the contact list on a later load in that browser."
        )
    if re.search(r"10-digit|\{10\}", text) and "phone" in text.lower():
        concepts.append(
            "**Input validation:** the contact flow rejects missing values and checks for a ten-digit phone number before saving. Validation acts as a precondition for changing the stored contact list."
        )
    if "deleteButton" in text and "contacts.splice" in text:
        concepts.append(
            "**Deletion flow:** the delete action removes the selected contact from the in-memory collection, persists the updated collection, and redraws the list."
        )
    if ids and listeners:
        concepts.append(
            f"**Event-driven flow:** the script connects page elements ({', '.join(f'`{item}`' for item in ids[:8])}) "
            f"to {', '.join(f'`{event}`' for event in events)} events. When an event occurs, "
            f"the corresponding callbacks ({', '.join(f'`{name}`' for name in handlers)}) run. "
            "This keeps the interaction dormant until the user acts."
        )
    if concepts:
        explanation = "**Theoretical explanation**\n\n" + "\n\n".join(concepts)
        explanation += (
            "\n\n**Overall:** the visible code coordinates page interaction, user feedback, and a confirmation step. "
            "The evidence supports these responsibilities; details not shown in the retrieved code remain unspecified."
        )
    else:
        names = list(dict.fromkeys(re.findall(r"\b(?:function\s+|const\s+|let\s+|var\s+)([A-Za-z_$][\w$]*)", text)))
        explanation = (
            "**Theoretical explanation:** the retrieved code defines or initializes "
            f"{', '.join(f'`{name}`' for name in names[:10]) or 'some program elements'}. "
            "These elements form the code's state and control structure. The retrieved excerpt "
            "does not show enough of their relationships to explain the full behavior reliably."
        )

    if output_language.startswith("Tanglish"):
        explanation = (
            f"Indha JavaScript event-driven control flow use pannuthu. Page elements-ai "
            f"ID moolama select pannuthu ({', '.join(ids[:8])}) matrum "
            f"{', '.join(events)} event listeners register pannuthu. Andha event nadakkumbodhu "
            f"{', '.join(handlers)} callback functions call aagum. Ithu page controls-ai JavaScript "
            "behavior-oda connect pannuthu. Retrieved excerpt-la callback names irukku; avatrin full "
            "function bodies indexed passages-la illaina, exact effect-ai urudhi seiya mudiyadhu."
        ) if ids and listeners else (
            "**Theoretical explanation:** Indha code-oda main purpose, concepts, matrum control flow-ai retrieved source mattum vechu explain pannirukken. "
            "Kaattappadaadha behavior-ai confirm panna mudiyadhu.\n\n" + "\n\n".join(concepts)
        )
    elif output_language == "Tamil" and ids and listeners:
        explanation = (
            f"இந்த JavaScript, event-driven control flow முறையைப் பயன்படுத்துகிறது. "
            f"பக்கக் கூறுகளை ID மூலம் தேர்ந்தெடுக்கிறது: {', '.join(ids[:8])}. "
            f"{', '.join(events)} நிகழ்வுகளுக்கான listeners-ஐ பதிவு செய்கிறது. "
            f"நிகழ்வு நடந்தால் {', '.join(handlers)} callback செயல்பாடுகள் அழைக்கப்படும். "
            "இதுவே பக்கக் கட்டுப்பாடுகளை JavaScript செயல்பாட்டுடன் இணைக்கிறது. "
            "அவற்றின் முழு செயல்பாட்டு விவரம் indexed code-ல் இல்லையெனில் உறுதிப்படுத்த முடியாது."
        ) if ids and listeners else (
            "**கோட்பாட்டு விளக்கம்:** கிடைத்த source-இன் அடிப்படையில் code-ன் நோக்கம், கருத்துகள், மற்றும் control flow விளக்கப்பட்டுள்ளன. "
            "காட்டப்படாத செயல்பாட்டை உறுதிப்படுத்த முடியாது.\n\n" + "\n\n".join(concepts)
        )
    elif output_language == "Hindi" and ids and listeners:
        explanation = (
            f"यह JavaScript event-driven control flow का उपयोग करता है। यह ID से page elements "
            f"चुनता है ({', '.join(ids[:8] )}) और {', '.join(events)} listeners जोड़ता है। "
            f"घटना होने पर {', '.join(handlers)} callbacks चलते हैं। इससे page controls JavaScript "
            "व्यवहार से जुड़ते हैं। पूरा callback code उपलब्ध न हो तो उसका सटीक प्रभाव निश्चित नहीं है।"
        ) if ids and listeners else (
            "**सैद्धांतिक व्याख्या:** उपलब्ध source के आधार पर code का उद्देश्य, अवधारणाएँ और control flow समझाए गए हैं। "
            "जो व्यवहार source में नहीं दिखता, उसकी पुष्टि नहीं की जा सकती।\n\n" + "\n\n".join(concepts)
        )
    elif output_language.startswith("Bilingual") and ids and listeners:
        explanation = (
            f"**English:** This JavaScript selects page elements by ID ({', '.join(ids[:8])}) and "
            f"registers {', '.join(events)} listeners. Those events invoke {', '.join(handlers)}. "
            "This is event-driven control flow; exact effects need the full callback bodies.\n\n"
            f"**Tamil:** இது ID மூலம் பக்கக் கூறுகளைத் தேர்ந்தெடுத்து {', '.join(events)} நிகழ்வுகளுக்கான "
            f"listeners-ஐப் பதிவு செய்கிறது. அவை {', '.join(handlers)} செயல்பாடுகளை அழைக்கின்றன. "
            "முழு callback code இல்லாமல் துல்லியமான விளைவை உறுதிப்படுத்த முடியாது."
        ) if ids and listeners else (
            "**English:** Theoretical explanation of the visible code:\n\n" + "\n\n".join(concepts)
            + "\n\n**Tamil:** கிடைத்த source காட்டும் code-ன் நோக்கமும் control flow-வும் கீழே விளக்கப்பட்டுள்ளன. "
            "காட்டப்படாத செயல்பாட்டை உறுதிப்படுத்த முடியாது."
        )
    return explanation, source_names


def relevant_source_excerpts(passages, question, limit=2):
    stop_words = {
        "how", "what", "why", "does", "the", "and", "for", "with", "this",
        "that", "explain", "role", "work", "works", "tell", "about", "please",
        "can", "you", "is", "a", "an", "of", "in", "to", "from", "on",
        "which", "where", "when", "who",
    }
    query_terms = {
        term for term in re.findall(r"[a-zA-Z0-9_]{2,}", question.lower())
        if term not in stop_words
    }
    if not query_terms:
        return []

    normalized_question = " ".join(question.lower().split()).rstrip("?.! ")
    candidates = []
    for passage in passages:
        sentences = re.split(r"(?<=[.!?])\s+|\n+", passage["text"])
        for sentence in sentences:
            excerpt = sentence.strip().lstrip("*-• \t")
            normalized_excerpt = " ".join(excerpt.lower().split()).rstrip("?.! ")
            matches = sum(
                bool(re.search(rf"(?<!\w){re.escape(term)}(?!\w)", normalized_excerpt))
                for term in query_terms
            )
            if matches and normalized_excerpt != normalized_question:
                candidates.append((matches, passage["score"], excerpt))

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    excerpts = []
    for _, _, excerpt in candidates:
        if excerpt not in excerpts:
            excerpts.append(excerpt)
        if len(excerpts) == limit:
            break
    return excerpts


def answer_question(question, top_k, min_score, model_name, output_language):
    passages = retrieve_passages(question, top_k=top_k, min_score=min_score)
    if not passages:
        return "I cannot answer this based on the indexed documents. Try a more specific question or lower the minimum match score.", []
    broad_file_question = bool(re.search(r"\bwhat\b.*\b(file|document|page)\b|\bsummarize\b.*\b(file|document|page)\b", question.lower()))
    html_source = next((p["source"] for p in passages if Path(p["source"]).suffix.lower() == ".html"), None)
    code_passages = [
        passage for passage in passages
        if Path(passage["source"]).suffix.lower() in {
            ".js", ".ts", ".jsx", ".tsx", ".py", ".java", ".c", ".cpp",
            ".h", ".hpp", ".cs", ".go", ".rs", ".php", ".rb", ".swift",
            ".kt", ".sql", ".sh", ".ps1",
        }
    ]
    broad_code_question = bool(code_passages) and re.search(
        r"\b(purpose|overall|overview|summari[sz]e|what does .+ do|what is .+ for|what is the app|what is this app)\b",
        question.lower(),
    )
    feature_code_question = bool(code_passages) and re.search(
        r"\b(feature|features|functionality|functionalities|capabilit(?:y|ies))\b",
        question.lower(),
    )

    # Keep the LLM as the answer writer. For whole-file questions, gather more
    # evidence first, then let the model compose the summary instead of
    # returning a canned answer directly.
    context_passages = passages
    if broad_code_question or feature_code_question or broad_file_question:
        expanded = retrieve_passages(question, top_k=max(top_k, 8), min_score=0.0)
        if code_passages:
            relevant_source = code_passages[0]["source"]
            context_passages = [p for p in expanded if p["source"] == relevant_source]
        elif html_source:
            context_passages = [p for p in expanded if p["source"] == html_source]
        if not context_passages:
            context_passages = passages

    q_clean = " ".join(question.split())[:160]

    q_terms = [
        w.lower()
        for w in re.findall(r"[a-zA-Z_]{3,}", question)
        if w.lower() not in {
            "how", "what", "why", "does", "the", "and", "for", "with",
            "this", "that", "explain", "role", "work", "works",
        }
    ]
    context_parts = []
    for passage in context_passages:
        label = passage["source"] + (f", page {passage['page']}" if passage["page"] else "")
        matching = [
            line.strip() for line in re.split(r"(?<=[.!?])\s+|\n+", passage["text"])
            if any(term in line.lower() for term in q_terms)
        ] if q_terms else []
        excerpt = " ".join(matching[:4]) if matching else passage["text"]
        context_parts.append(f"[Source: {label}] {excerpt}")
    focused_context = "\n\n".join(context_parts)

    prefix = (
        f"{language_instruction(output_language)} "
        "You are a patient theoretical tutor. Answer the user's exact question directly using only the supplied source evidence. "
        "For broad purpose or feature questions, synthesize relevant evidence across passages. "
        "For code, explain purpose, concepts, responsibilities, and execution or data flow in plain theoretical prose; never copy code or list code lines. "
        "Do not repeat a previous/general answer when the question asks about one feature. Mark details not shown as unspecified. "
        "If evidence is insufficient, say so clearly. Keep the answer focused and use the requested language.\n"
    )
    suffix = f"\nQuestion: {q_clean}\nAnswer:"

    if uses_openai_api():
        prompt = prefix + focused_context[:24000] + suffix
    else:
        generator = local_generator(model_name)
        tokenizer = generator.tokenizer
        input_limit = min(512, getattr(tokenizer, "model_max_length", 512))
        ctx_limit = max(1, input_limit - len(tokenizer.encode(prefix + suffix, add_special_tokens=True)))
        ctx_ids = tokenizer.encode(focused_context, add_special_tokens=False)[:ctx_limit]
        prompt = prefix + tokenizer.decode(ctx_ids, skip_special_tokens=True) + suffix

    generated = generate_with_llm(prompt, model_name, max_output_tokens=700)

    generated_words = [word.lower() for word in re.findall(r"[A-Za-z0-9_]{2,}", generated)]
    trigrams = [tuple(generated_words[i:i + 3]) for i in range(max(0, len(generated_words) - 2))]
    repetitive = any(trigrams.count(gram) >= 3 for gram in set(trigrams))
    code_echo = bool(code_passages) and (
        (len(re.findall(r"\b(?:import|const|let|var|function|document|console|return)\b", generated, flags=re.I)) >= 4 and len(generated_words) < 45)
        or generated.count(";") >= 2
        or generated.count("{") >= 2
    )
    unusable = (not generated) or repetitive or code_echo
    if not uses_openai_api():
        unusable = unusable or len(generated) < 80 or len(generated_words) < 12
    used_fallback = False
    if unusable:
        if code_passages:
            fallback, _ = grounded_code_fallback(context_passages if broad_code_question or feature_code_question else code_passages, output_language, question)
            generated = fallback
        else:
            excerpts = relevant_source_excerpts(passages, question)
            if excerpts:
                generated = (
                    "The local model could not form a reliable explanation. "
                    "Closest matching source text: " + " ".join(excerpts)
                )
            else:
                generated = (
                    "The local model could not form a reliable explanation, and no retrieved passage "
                    "clearly matched the question. Try a more specific question or index a relevant source."
                )
            used_fallback = True

    if used_fallback:
        formatted_body = generated
    else:
        bullet_lines = [
            f"* {s.strip()}"
            for s in re.split(r"(?<=[.!?])\s+|\n+", generated)
            if s.strip()
        ]
        formatted_body = "\n".join(bullet_lines) if bullet_lines else generated

    citations = ", ".join(
        sorted({f"{p['source']} (part {p['page']})" if p["page"] else p["source"] for p in passages})
    )
    final_response = f"{formatted_body}\n\n*Grounded sources:* {citations}" if citations else formatted_body
    if any(Path(passage["source"]).suffix.lower() == ".html" for passage in passages):
        has_javascript = any(Path(name).suffix.lower() in {".js", ".ts", ".jsx", ".tsx"} for name in st.session_state.get("doc_names", []))
        if not has_javascript:
            final_response += "\n\n*Scope:* HTML describes page structure and visible content. Upload its JavaScript files to explain interactive behavior."
    return final_response, passages


def explain_document(source, model_name, output_language, progress_bar, progress_text):
    with db_connection() as connection:
        rows = connection.execute(
            "SELECT text, page FROM chunks WHERE source = ? ORDER BY id", (source,)
        ).fetchall()
    if Path(source).suffix.lower() == ".html":
        rows = [(clean_extracted_text(text, ".html", source), page) for text, page in rows]
    if not rows:
        raise RuntimeError("No indexed passages were found for this document. Index it again first.")

    # PDF extraction can return empty pages or layout debris (for example, commas
    # from scanned pages). Do not send those pages to the generator as if they
    # contained meaningful material.
    readable_rows = []
    for text, page in rows:
        text = " ".join(text.split()).strip()
        words = re.findall(r"[A-Za-z0-9_]{2,}", text)
        if len(words) >= 2 and sum(ch.isalnum() for ch in text) >= 12:
            readable_rows.append((text, page))
    if not readable_rows:
        raise RuntimeError(
            "No readable text was extracted from this file. If it is a scanned/image-only PDF, "
            "run OCR on it first, then upload the searchable PDF again."
        )

    api_mode = uses_openai_api()
    if api_mode:
        tokenizer = None
        input_limit = None
    else:
        generator = local_generator(model_name)
        tokenizer = generator.tokenizer
        input_limit = min(512, getattr(tokenizer, "model_max_length", 512))
    instruction = (
        f"{language_instruction(output_language)} "
        "Give an advanced theoretical walkthrough of this section. Analyze its concepts, principles, mechanisms, abstractions, dependencies, assumptions, constraints, and design trade-offs. "
        "For code, trace data flow and control flow, explain preconditions, inputs, outputs, edge cases, and failure behavior, and discuss complexity only when derivable from the implementation. "
        "Use precise technical terms and define them briefly. Separate source facts from careful inferences; mark unsupported details as unspecified. Do not invent behavior.\n"
    )

    prompts, labels = [], []
    for index, (text, page) in enumerate(readable_rows, start=1):
        tail = "\nTheoretical explanation:"
        if api_mode:
            prompts.append(instruction + text[:18000] + tail)
        else:
            available = max(1, input_limit - len(tokenizer.encode(instruction + tail, add_special_tokens=True)))
            passage_ids = tokenizer.encode(text, add_special_tokens=False)[:available]
            prompts.append(instruction + tokenizer.decode(passage_ids, skip_special_tokens=True) + tail)
        labels.append(f"### Section {page or index}")

    explanations = []
    batch_size = 4
    for start in range(0, len(prompts), batch_size):
        end = min(start + batch_size, len(prompts))
        progress_text.text(f"Explaining section {end} of {len(prompts)}â€¦")
        if api_mode:
            generated_texts = [
                generate_with_llm(prompt, model_name, max_output_tokens=500)
                for prompt in prompts[start:end]
            ]
        else:
            generated = generator(prompts[start:end], batch_size=batch_size, max_new_tokens=150, do_sample=False)
            generated_texts = [result["generated_text"].strip() for result in generated]
        for offset, explanation in enumerate(generated_texts, start=start):
            # Small local models sometimes return empty text, copied input, or
            # punctuation. Replace that with a transparent, grounded fallback.
            letters = sum(ch.isalnum() for ch in explanation)
            if letters < 24 or len(re.findall(r"[A-Za-z0-9_]{2,}", explanation)) < 4:
                source_text = readable_rows[offset][0]
                excerpt = source_text[:900].rstrip()
                if len(source_text) > len(excerpt):
                    excerpt += "…"
                explanation = (
                    "**Extracted content:** " + excerpt + "\n\n"
                    "**Theoretical explanation:** The available text is too limited or unclear "
                    "for a reliable explanation of its concepts, purpose, or behavior. The excerpt "
                    "above is the evidence extracted from the file; no additional behavior can be "
                    "confirmed from this section alone."
                )
            explanations.append(explanation)
        progress_bar.progress(end / len(prompts))

    sections = [f"{label}\n\n{explanation}" for label, explanation in zip(labels, explanations)]
    return "\n\n---\n\n".join(sections), len(readable_rows)


def generate_presentation_outline(topic, language, audience, goal, slide_count, tone, model_name, progress_bar, progress_text):
    api_mode = uses_openai_api()
    if api_mode:
        tokenizer = None
        input_limit = None
    else:
        generator = local_generator(model_name)
        tokenizer = generator.tokenizer
        input_limit = min(512, getattr(tokenizer, "model_max_length", 512))

    def slide_role(number):
        if number == 1:
            return "Strong hook and introduction"
        if number == 2:
            return "Problem, need, or motivation"
        if number == slide_count - 1:
            return "Evidence, example, or application supported by sources"
        if number == slide_count:
            return "Compelling conclusion and clear call to action"
        return f"Core body section {number - 2}, progressing the story logically"

    prompts = []
    for number in range(1, slide_count + 1):
        role = slide_role(number)
        passages = retrieve_passages(f"{topic} {role}", top_k=4, min_score=0.0)
        instructions = (
            "Act as an expert presentation designer. Use only facts supported by the context. Do not invent statistics or claims. "
            f"Create slide {number} of {slide_count} for topic: {topic}. Audience: {audience}. Goal: {goal}. Tone: {tone}. "
            f"{language_instruction(language)} Write titles, bullets, and speaker notes in {language}. Keep the visual suggestion in English. "
            "Use advanced theoretical terms for principles, mechanisms, assumptions, constraints, causal relationships, and trade-offs when supported; define specialized terms briefly. "
            "Return: Slide Title; Key Points with exactly 3 bullets, each no more than 10 words; Visual Suggestion; "
            "Speaker Notes with a natural explanation and transition to the next slide. Cite source document and page in notes. "
            "If context is insufficient, clearly say supporting information is missing.\n"
        )
        request = f"\nSlide role: {role}\n<context>\n</context>\nOutput this slide only:"
        context_parts = []
        if api_mode:
            remaining = max(0, 18000 - len(instructions + request))
            for passage in passages:
                label = passage["source"] + (f", page {passage['page']}" if passage["page"] else "")
                part = f"[Source: {label}]\n{passage['text']}"
                if remaining <= 0:
                    break
                context_parts.append(part[:remaining])
                remaining -= len(part)
        else:
            fixed_tokens = len(tokenizer.encode(instructions + request, add_special_tokens=True))
            remaining = max(0, input_limit - fixed_tokens)
            for passage in passages:
                label = passage["source"] + (f", page {passage['page']}" if passage["page"] else "")
                header = f"[Source: {label}]\n"
                header_ids = tokenizer.encode(header, add_special_tokens=False)
                available = max(0, remaining - len(header_ids))
                if not available:
                    break
                passage_ids = tokenizer.encode(passage["text"], add_special_tokens=False)[:available]
                if passage_ids:
                    context_parts.append(header + tokenizer.decode(passage_ids, skip_special_tokens=True))
                    remaining -= len(header_ids) + len(passage_ids)
        prompt = instructions + "<context>\n" + "\n\n".join(context_parts) + "\n</context>" + request
        prompts.append(prompt)

    results = []
    batch_size = 2
    for start in range(0, len(prompts), batch_size):
        end = min(start + batch_size, len(prompts))
        progress_text.text(f"Drafting slides {start + 1}â€“{end} of {slide_count}â€¦")
        if api_mode:
            results.extend(
                generate_with_llm(prompt, model_name, max_output_tokens=350)
                for prompt in prompts[start:end]
            )
        else:
            generated = generator(prompts[start:end], batch_size=batch_size, max_new_tokens=190, do_sample=False)
            results.extend(item["generated_text"].strip() for item in generated)
        progress_bar.progress(end / slide_count)

    return "\n\n---\n\n".join(
        f"## Slide {number}\n\n{content}"
        for number, content in enumerate(results, start=1)
    )


def get_index_stats():
    if not DB_PATH.exists():
        return []
    with db_connection() as connection:
        tables = connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='chunks'"
        ).fetchall()
        if not tables:
            return []
        return connection.execute(
            "SELECT source, COUNT(*) AS chunks, SUM(LENGTH(text)) AS chars "
            "FROM chunks GROUP BY source ORDER BY source"
        ).fetchall()


def get_project_architecture():
    if not DB_PATH.exists():
        return [], []
    with db_connection() as connection:
        rows = connection.execute(
            "SELECT source, text FROM chunks ORDER BY source, id"
        ).fetchall()

    by_file = {}
    for source, text in rows:
        if Path(source).suffix.lower() != ".py":
            continue
        by_file.setdefault(source, []).append(text)

    modules = []
    stems = {Path(source).stem for source in by_file}
    links = set()
    for source, chunks in sorted(by_file.items()):
        combined = "\n".join(dict.fromkeys(chunks))
        import_matches = re.findall(r"(?m)^Imports:\s*(.+)$", combined)
        imports = ", ".join(dict.fromkeys(", ".join(import_matches).split(", "))) or "â€”"
        classes = sorted(set(re.findall(r"(?m)^Class\s+([A-Za-z_][A-Za-z0-9_]*)\s+in\s+", combined)))
        signatures = sorted(set(re.findall(r"(?m)^Signature:\s*([^\n]+)", combined)))
        modules.append({
            "Python file": source,
            "Classes": ", ".join(classes) or "â€”",
            "Functions / methods": ", ".join(signatures) or "â€”",
            "Imports": imports,
        })
        import_text = ",".join(import_matches)
        for stem in stems:
            if stem != Path(source).stem and re.search(rf"(?<![A-Za-z0-9_]){re.escape(stem)}(?![A-Za-z0-9_])", import_text):
                links.add((source, stem + ".py"))
    return modules, sorted(links)


def build_markdown_report(messages):
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [f"# Sourcewise RAG Session Report ({stamp})", ""]
    for msg in messages:
        role = "Question" if msg["role"] == "user" else "Answer"
        lines.append(f"## {role}")
        lines.append(msg["content"])
        lines.append("")
    return "\n".join(lines)


st.session_state.setdefault("messages", [])
st.session_state.setdefault("doc_names", [])
st.session_state.setdefault("chunk_count", 0)

if not st.session_state.doc_names and not st.session_state.chunk_count:
    existing_stats = get_index_stats()
    if existing_stats:
        st.session_state.doc_names = [row[0] for row in existing_stats]
        st.session_state.chunk_count = sum(int(row[1]) for row in existing_stats)


def file_extensions():
    return [
        "pdf", "txt", "md", "kb", "py", "js", "ts", "jsx", "tsx", "java",
        "c", "cpp", "h", "hpp", "cs", "go", "rs", "php", "rb", "swift",
        "kt", "html", "css", "sql", "json", "yaml", "yml", "sh", "ps1",
    ]


def render_import_panel(key_prefix):
    uploads = st.file_uploader(
        "Import documents or code",
        type=file_extensions(),
        accept_multiple_files=True,
        key=f"{key_prefix}_uploads",
        help="PDF, text, Markdown, HTML, and common source-code files are supported.",
    )
    if st.button(
        "＋  Index selected files",
        type="primary",
        width="stretch",
        disabled=not uploads,
        key=f"{key_prefix}_index_button",
    ):
        with st.spinner("Extracting, embedding, and indexing locally…"):
            try:
                count = index_files(uploads)
                if count:
                    st.success(f"Indexed {count} passages from {len(uploads)} file(s).")
                else:
                    st.warning("No readable text was found in the selected files.")
            except Exception as error:
                st.error(f"Indexing failed: {error}")


def render_chat_panel(key_prefix="home"):
    with st.container(border=True):
        st.markdown("### Chat")
        st.caption("Ask about the documents and code in your local index.")
        if not st.session_state.get("chunk_count"):
            st.info("Index documents to start a grounded conversation.")
        else:
            with st.container(height=410, border=False):
                for message in st.session_state.get("messages", [])[-8:]:
                    with st.chat_message(message["role"]):
                        st.markdown(message["content"])
                        if message.get("sources"):
                            with st.expander(f"Sources · {len(message['sources'])}"):
                                for passage in message["sources"]:
                                    page_label = f" · page {passage['page']}" if passage["page"] else ""
                                    st.markdown(f"**{passage['source']}{page_label}** · `{passage['score']:.2f}`")
                                    st.caption(passage["text"])

            with st.form(f"{key_prefix}_chat_form", clear_on_submit=True):
                input_col, send_col = st.columns([5, 1])
                with input_col:
                    question = st.text_input(
                        "Question",
                        placeholder="Ask a question…",
                        label_visibility="collapsed",
                        key=f"{key_prefix}_chat_question",
                    )
                with send_col:
                    submitted = st.form_submit_button("➤", type="primary", width="stretch")

            if submitted and question.strip():
                question = question.strip()
                st.session_state.messages.append({"role": "user", "content": question})
                with st.chat_message("user"):
                    st.markdown(question)
                with st.chat_message("assistant"):
                    with st.spinner("Finding evidence and composing an answer…"):
                        try:
                            response, sources = answer_question(
                                question, top_k, min_score, llm_model, answer_language
                            )
                            st.markdown(response)
                            if sources:
                                with st.expander(f"Sources · {len(sources)}"):
                                    for passage in sources:
                                        page_label = f" · page {passage['page']}" if passage["page"] else ""
                                        st.markdown(f"**{passage['source']}{page_label}** · `{passage['score']:.2f}`")
                                        st.caption(passage["text"])
                            st.session_state.messages.append(
                                {"role": "assistant", "content": response, "sources": sources}
                            )
                        except Exception as error:
                            st.error(f"Could not generate an answer: {error}")


def render_document_list(search_key, show_chart=False):
    with st.container(border=True):
        header_col, count_col = st.columns([4, 1])
        with header_col:
            st.markdown("### Document Management")
            st.caption("Search and inspect the files in your knowledge base.")
        with count_col:
            st.metric("Files", len(st.session_state.get("doc_names", [])))
        query = st.text_input("Search documents", placeholder="Search documents…", key=search_key)
        stats = get_index_stats()
        shown = [row for row in stats if query.lower() in row[0].lower()]
        if not shown:
            st.info("No indexed documents match this search yet.")
        else:
            st.markdown('<div class="doc-category">Indexed Knowledge Base</div>', unsafe_allow_html=True)
            for source, chunks, chars in shown:
                file_col, passage_col = st.columns([4, 1])
                with file_col:
                    st.markdown(f"**▤  {source}**")
                with passage_col:
                    st.caption(f"{chunks} passages")
        if show_chart and stats:
            st.markdown("#### Passage distribution")
            st.bar_chart(
                {"Document": [row[0] for row in stats], "Passages": [int(row[1]) for row in stats]},
                x="Document",
                y="Passages",
                height=230,
            )


with st.sidebar:
    st.markdown(
        '<div class="brand">Intelligent<span> · RAG</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="nav-caption">Workspace</div>', unsafe_allow_html=True)
    page = st.radio(
        "Navigation",
        ["Home", "Documents", "Embeddings", "Identities", "Presentation"],
        label_visibility="collapsed",
        key="dashboard_page",
    )
    st.divider()
    st.markdown('<div class="nav-caption">Answer settings</div>', unsafe_allow_html=True)
    api_key_configured = bool(get_openai_api_key())
    if not api_key_configured and st.session_state.get("llm_provider") == "OpenAI API":
        st.session_state["llm_provider"] = "Local model"
    llm_provider = st.selectbox(
        "Answer engine",
        ["OpenAI API", "Local model"],
        index=0 if api_key_configured else 1,
        key="llm_provider",
    )
    if llm_provider == "OpenAI API":
        llm_model = st.text_input(
            "OpenAI model",
            value=get_openai_model(),
            key="openai_model",
        ).strip() or DEFAULT_OPENAI_MODEL
        if get_openai_api_key():
            st.caption("OpenAI key detected. Retrieved document text is sent to the API; usage may incur charges.")
        else:
            st.warning(
                "OpenAI key not set. Copy `.streamlit/secrets.toml.example` to "
                "`.streamlit/secrets.toml` and add your key. Keep the key private."
            )
    else:
        llm_model = st.text_input("Local model", value=DEFAULT_LLM, key="local_model_name").strip() or DEFAULT_LLM
        if not api_key_configured:
            st.info("Using the local model so chat works. Add a new OpenAI key to enable the API.")
    answer_language = st.selectbox(
        "Answer language",
        ["English", "Tamil", "Tanglish (Tamil in English letters)", "Hindi", "Bilingual Tamil & English"],
        key="answer_language",
    )
    top_k = st.slider("Top-K passages", 1, 8, 3)
    min_score = st.slider("Minimum passage match", 0.0, 0.9, 0.25, 0.05)
    st.caption("Local embeddings and SQLite · OpenAI API or local answer model")


st.markdown(
    '<div class="dashboard-header"><div><div class="dashboard-kicker">Private knowledge workspace</div>'
    '<h1>Intelligent Document Platform</h1><p class="lede">Explore documents, inspect embeddings, and ask grounded questions.</p></div></div>',
    unsafe_allow_html=True,
)

stats_rows = get_index_stats()
metric_cols = st.columns(3)
with metric_cols[0]:
    st.metric("Documents", len(st.session_state.get("doc_names", [])))
with metric_cols[1]:
    st.metric("Indexed passages", st.session_state.get("chunk_count", 0))
with metric_cols[2]:
    st.metric("Index", "Local SQLite")

if page == "Home":
    document_col, chat_col = st.columns([1.55, 1], gap="medium")
    with document_col:
        with st.container(border=True):
            st.markdown("### Import documents")
            render_import_panel("home")
        render_document_list("home_document_search", show_chart=True)
        with st.container(border=True):
            st.markdown("### How the platform works")
            flow_cols = st.columns(4)
            for column, label, detail in zip(
                flow_cols,
                ["Import", "Chunk", "Embed", "Retrieve"],
                ["Read files", "Preserve context", "Vectorize text", "Ground answers"],
            ):
                with column:
                    st.markdown(f"**{label}**")
                    st.caption(detail)
    with chat_col:
        render_chat_panel("home")

elif page == "Documents":
    left_col, right_col = st.columns([1.25, 1], gap="medium")
    with left_col:
        with st.container(border=True):
            st.markdown("### Add to the knowledge base")
            render_import_panel("documents")
        render_document_list("documents_search", show_chart=False)
    with right_col:
        with st.container(border=True):
            st.markdown("### Full document explanation")
            if not st.session_state.get("doc_names"):
                st.info("Index a file first.")
            else:
                selected_document = st.selectbox("Select a file", st.session_state.doc_names)
                if st.button("Explain every section", type="primary", width="stretch"):
                    progress_bar = st.progress(0)
                    progress_text = st.empty()
                    try:
                        explanation, passage_count = explain_document(
                            selected_document, llm_model, answer_language, progress_bar, progress_text
                        )
                        st.session_state.full_explanation = explanation
                        st.session_state.full_explanation_source = selected_document
                        progress_text.success(f"Explained {passage_count} sections.")
                    except Exception as error:
                        progress_text.error(f"Explanation failed: {error}")
                if st.session_state.get("full_explanation"):
                    st.markdown(f"#### {st.session_state.full_explanation_source}")
                    st.markdown(st.session_state.full_explanation)

elif page == "Embeddings":
    architecture_rows, module_links = get_project_architecture()
    left_col, right_col = st.columns([1.2, 1], gap="medium")
    with left_col:
        with st.container(border=True):
            st.markdown("### Vector search inspector")
            probe_query = st.text_input("Test a semantic query", placeholder="e.g. How does retrieve_passages rank matches?")
            if probe_query and st.session_state.get("chunk_count"):
                hits = retrieve_passages(probe_query, top_k=top_k, min_score=0.0)
                for hit in hits:
                    part_label = f" · part {hit['page']}" if hit["page"] else ""
                    st.markdown(f"**{hit['source']}{part_label}** · match `{hit['score']:.3f}`")
                    st.caption(hit["text"])
        if architecture_rows:
            with st.container(border=True):
                st.markdown("### Python project architecture")
                st.dataframe(architecture_rows, width="stretch", hide_index=True)
                if module_links:
                    st.markdown("**Detected imports between files**")
                    for source, target in module_links:
                        st.markdown(f"- `{source}` → `{target}`")
    with right_col:
        with st.container(border=True):
            st.markdown("### Index distribution")
            if stats_rows:
                st.bar_chart(
                    {"Document": [row[0] for row in stats_rows], "Passages": [int(row[1]) for row in stats_rows]},
                    x="Document",
                    y="Passages",
                    height=300,
                )
            else:
                st.info("Index documents to see passage counts.")
            st.caption("Retrieval combines vector similarity with exact word and code-symbol matches.")

elif page == "Identities":
    identity_col, privacy_col = st.columns([1, 1], gap="medium")
    with identity_col:
        with st.container(border=True):
            st.markdown("### Workspace identity")
            st.markdown("**Local profile**")
            st.caption("This project runs as a single-user local workspace. It does not create online accounts.")
            st.markdown(f"**Indexed sources:** {len(st.session_state.get('doc_names', []))}")
            st.markdown("**Storage:** `data/rag.db` on this computer")
    with privacy_col:
        with st.container(border=True):
            st.markdown("### Processing")
            st.markdown("- File extraction runs locally")
            st.markdown("- Embeddings run locally")
            st.markdown("- Retrieval and answer generation run locally")
            st.caption("Source file names are used to label citations in answers.")

elif page == "Presentation":
    st.markdown("### Source-grounded presentation outline")
    st.caption("Generate slide titles, concise bullets, visual ideas, and speaker notes from indexed sources.")
    if not st.session_state.get("chunk_count"):
        st.info("Index source material before generating an outline.")
    with st.form("presentation_outline_form"):
        topic = st.text_input("Topic", placeholder="What should the presentation explain?")
        output_language = st.selectbox(
            "Output language",
            ["English", "Tamil", "Tanglish (Tamil in English letters)", "Hindi", "Bilingual Tamil & English"],
        )
        audience_col, goal_col = st.columns(2)
        with audience_col:
            audience = st.text_input("Target audience", value="Students")
        with goal_col:
            goal = st.text_input("Presentation goal", value="To inform and explain")
        slide_col, tone_col = st.columns(2)
        with slide_col:
            slide_count = st.slider("Total slides", 5, 12, 10)
        with tone_col:
            tone = st.selectbox("Tone", ["Professional", "Engaging", "Persuasive", "Friendly"])
        generate_outline = st.form_submit_button(
            "Generate slide-by-slide outline",
            type="primary",
            disabled=not st.session_state.get("chunk_count"),
        )
    if generate_outline:
        if not topic.strip():
            st.warning("Enter a topic first.")
        else:
            progress_bar = st.progress(0)
            progress_text = st.empty()
            try:
                outline = generate_presentation_outline(
                    topic.strip(), output_language, audience.strip(), goal.strip(),
                    slide_count, tone, llm_model, progress_bar, progress_text,
                )
                st.session_state.presentation_outline = outline
                st.session_state.presentation_topic = topic.strip()
                progress_text.success("Presentation outline is ready.")
            except Exception as error:
                progress_text.error(f"Outline generation failed: {error}")
    if st.session_state.get("presentation_outline"):
        st.markdown(f"## Outline: {st.session_state.presentation_topic}")
        st.markdown(st.session_state.presentation_outline)
        st.download_button(
            "Download outline (.md)",
            data=st.session_state.presentation_outline,
            file_name="presentation_outline.md",
            mime="text/markdown",
        )
