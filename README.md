# Sourcewise RAG

A document question-answering app using Streamlit, Sentence Transformers, SQLite, and the OpenAI Responses API, with a local model option.

## Run locally

Python 3.10 or newer is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit. Add PDF, TXT, Markdown, UTF-8 `.kb`, or common source code files such as `.py`, `.js`, `.ts`, `.java`, `.cpp`, and `.sql` (up to 1 GB each) in the sidebar and select **Index documents**. The index is stored in `data/rag.db`.

To use OpenAI for answers, copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`, enter your key in that local file, and restart the app. The key is excluded by `.gitignore`; never commit it or paste it into chat. Retrieved passages and prompts are sent to OpenAI when you ask questions, explain files, or generate a presentation. API usage may incur charges. Have a parent or guardian manage the account, key, and usage limit.

The sidebar lets you choose **OpenAI API** or **Local model**. Local embeddings and SQLite retrieval continue to run on this computer. The default API model is configurable and defaults to `gpt-6.1-terra`.

In VS Code, run **Terminal → Run Task → Run RAG app on port 8501**, then open port `8501` from the **Ports** panel. In a regular local browser, use `http://localhost:8501/`.

Each indexing run replaces the existing local index. Uploads, embeddings, and retrieval stay on your computer. In **OpenAI API** mode, retrieved document passages are sent to OpenAI for answer generation; switch to **Local model** to keep generation local.

The **Presentation Outline** tab generates a source-grounded, slide-by-slide outline. Enter a topic, output language, audience, goal, slide count, and tone; then generate or download the Markdown outline. Retrieval combines semantic similarity with exact keyword and code-symbol matches. Q&A can decline when no indexed passage meets the minimum match score instead of answering from a weak match.

For Python source files, indexing also extracts module imports, classes, function signatures, referenced calls, line ranges, docstrings, and short implementation excerpts with Python's AST parser. The **Index & Search Inspector** tab uses this metadata to show a project architecture inventory and detected imports between indexed modules without executing uploaded code.
