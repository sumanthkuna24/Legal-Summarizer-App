# app.py
import streamlit as st
import fitz  # PyMuPDF
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import re

# ---------------------------
# Config / defaults
# ---------------------------
DEFAULT_MODEL = "sshleifer/distilbart-cnn-12-6"  # small & fast summarization model
CHUNK_SIZE_CHARS = 3000  # chunk large docs into ~3k char pieces, adjust if needed

# ---------------------------
# Cached model loader
# ---------------------------
@st.cache_resource
def load_model_and_tokenizer(model_name: str):
    """Load tokenizer + model once (cached by Streamlit)."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return tokenizer, model, device

# ---------------------------
# Helper functions
# ---------------------------
def extract_text_from_pdf(file):
    try:
        doc = fitz.open(stream=file.read(), filetype="pdf")
        text = ""
        for page in doc:
            text += page.get_text()
        return text
    except Exception as e:
        st.error(f"Failed to extract text from PDF: {e}")
        return ""

def chunk_text_by_chars(text: str, max_chars=CHUNK_SIZE_CHARS):
    """Split long text into smaller chunks (try to split at sentence end)."""
    text = text.strip()
    if not text:
        return []
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + max_chars)
        if end < n:
            # try to split at the last period/comma/newline before end
            split_pos = max(text.rfind(". ", start, end), text.rfind("\n", start, end), text.rfind("; ", start, end))
            if split_pos and split_pos > start:
                end = split_pos + 1
        chunks.append(text[start:end].strip())
        start = end
    return chunks

def _prepare_input_for_model(chunk: str, model_name: str):
    """Some models (like t5) expect a 'summarize:' prefix; BART models do not."""
    if "t5" in model_name:
        return "summarize: " + chunk
    return chunk

def summarise_chunk(chunk: str, tokenizer, model, device, model_name, max_len=120):
    input_text = _prepare_input_for_model(chunk, model_name)
    inputs = tokenizer.encode(input_text, return_tensors="pt", truncation=True, max_length=1024)
    inputs = inputs.to(device)
    with torch.no_grad():
        summary_ids = model.generate(
            inputs,
            max_length=max_len,
            min_length=30,
            length_penalty=2.0,
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=3
        )
    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)

def summarise_long_text(text: str, tokenizer, model, device, model_name, chunk_max_chars=CHUNK_SIZE_CHARS):
    chunks = chunk_text_by_chars(text, max_chars=chunk_max_chars)
    if not chunks:
        return ""
    if len(chunks) == 1:
        return summarise_chunk(chunks[0], tokenizer, model, device, model_name)
    # Summarize each chunk, then summarize the concatenation
    partial_summaries = []
    for i, chunk in enumerate(chunks):
        with st.spinner(f"Summarizing chunk {i+1}/{len(chunks)}..."):
            partial = summarise_chunk(chunk, tokenizer, model, device, model_name, max_len=120)
            partial_summaries.append(partial)
    combined = " ".join(partial_summaries)
    # final short summary
    final = summarise_chunk(combined, tokenizer, model, device, model_name, max_len=150)
    return final

# ---------------------------
# Risk clause detection (kept and lightly improved)
# ---------------------------
RISKY_KEYWORDS = {
    "Indemnity": ["indemnify", "indemnification", "liabilities", "hold harmless"],
    "Termination": ["terminate", "termination", "breach"],
    "Confidentiality": ["confidential", "non-disclosure", "NDA", "non disclosure"],
    "Penalty": ["penalty", "fine", "violation", "charge"],
    "Liability": ["liable", "liability", "responsible"],
    "Dispute": ["dispute", "litigation", "arbitration", "governing law"]
}

COLOR = {
    "Indemnity": "#ffb3b3",
    "Termination": "#ffd9b3",
    "Confidentiality": "#b3d9ff",
    "Penalty": "#ffb3ff",
    "Liability": "#ffffb3",
    "Dispute": "#d9b3ff"
}

def classify_clause(clause):
    tags = []
    for tag, keywords in RISKY_KEYWORDS.items():
        for kw in keywords:
            if kw.lower() in clause.lower():
                tags.append(tag)
                break
    return tags

def get_colored_html(clause, tags):
    if tags:
        tag = tags[0]
        return f"<span style='background-color:{COLOR[tag]}; padding:2px'>{clause}</span>"
    return clause

def detect_risky_clauses(text):
    # split by sentences/line breaks/semicolons
    clauses = re.split(r'(?<=[\.\n;])\s+', text.strip())
    risky_only = []
    full_highlight = []
    for clause in clauses:
        if not clause.strip():
            continue
        tags = classify_clause(clause)
        html = get_colored_html(clause, tags)
        full_highlight.append(html)
        if tags:
            risky_only.append((clause.strip(), tags))
    scrollable_full = f'''
    <div style="max-height:300px; overflow-y:auto; padding:10px; border:1px solid #ddd;">
        {' '.join(full_highlight)}
    </div>
    '''
    return scrollable_full, risky_only

def explain_risk_clauses(risky_clauses, tokenizer, model, device, model_name):
    explanations = []
    for clause, tags in risky_clauses:
        explanation = summarise_chunk(clause, tokenizer, model, device, model_name, max_len=60)
        tag_display = f"**{' / '.join(tags)}**"
        explanations.append((tag_display, clause, explanation))
    return explanations

# ---------------------------
# Streamlit UI
# ---------------------------
st.set_page_config(page_title="Legal Summarizer + Clause Highlighter", layout="centered")
st.title("⚖️ Legal Document Summarizer + Risk Clause Detector")

# Sidebar - model selection & tips
st.sidebar.header("Settings")
model_name = st.sidebar.selectbox(
    "Summarization model (choose small for Streamlit Cloud):",
    options=[DEFAULT_MODEL, "t5-small", "t5-base (not recommended on free tier)"],
    index=0
)
st.sidebar.markdown("**Notes:**\n- `t5-base` may not run on free Streamlit Cloud (out of memory). Use `t5-small` or `distilbart` for faster cold starts.")

# Load model & tokenizer (cached)
with st.spinner("Loading model... (this will happen only once)"):
    tokenizer, model, device = load_model_and_tokenizer(model_name)

input_method = st.radio("Choose Input Method:", ("Upload PDF", "Paste Text"))
raw_text = ""

if input_method == "Upload PDF":
    uploaded_file = st.file_uploader("📄 Upload a legal PDF file", type="pdf")
    if uploaded_file:
        raw_text = extract_text_from_pdf(uploaded_file)
        if raw_text:
            st.success("✅ PDF uploaded and text extracted.")
elif input_method == "Paste Text":
    raw_text = st.text_area("✍️ Paste your legal document content below:", height=300)

if st.button("🔍 Generate Summary & Detect Risks"):
    if raw_text.strip():
        if len(raw_text) > 200000:
            st.warning("Input is very large — this may take time or use a lot of memory. Consider uploading smaller parts.")
        with st.spinner("Generating summary and detecting risky clauses... This can take some time for long docs."):
            summary = summarise_long_text(raw_text, tokenizer, model, device, model_name)
            scrollable_html, risky_clauses = detect_risky_clauses(raw_text)

            # Save to session
            st.session_state["summary"] = summary
            st.session_state["scrollable_html"] = scrollable_html
            st.session_state["risky_clauses"] = risky_clauses
            st.session_state["raw_text"] = raw_text
    else:
        st.warning("⚠️ Please upload a file or paste some text.")

# Display results
if "summary" in st.session_state:
    st.subheader("📝 Summary")
    st.write(st.session_state["summary"])

    st.subheader("🚨 Risk Clause Detection View")
    view_option = st.radio("Choose how you want to view risky clauses:",
                           ["Show in full document", "Only risky clauses", "Explain risky clauses"])

    if view_option == "Show in full document":
        st.markdown(st.session_state["scrollable_html"], unsafe_allow_html=True)

    elif view_option == "Only risky clauses":
        risky_clauses = st.session_state["risky_clauses"]
        if risky_clauses:
            for clause, tags in risky_clauses:
                st.markdown(f"""
                <div style='background-color:#ffe6e6;padding:8px;border-left:5px solid red;margin-bottom:5px;'>
                <b>{' / '.join(tags)}:</b> {clause}
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("✅ No risky clauses found.")

    elif view_option == "Explain risky clauses":
        risky_clauses = st.session_state["risky_clauses"]
        if risky_clauses:
            st.info("📘 These are AI-generated short explanations of risky clauses.")
            with st.spinner("🧠 Generating explanations for risky clauses. This may take a few seconds..."):
                risky_clauses = risky_clauses[:6]  # limit for performance
                explanations = explain_risk_clauses(risky_clauses, tokenizer, model, device, model_name)

            for tag, clause, explanation in explanations:
                st.markdown(f"""
                <div style='padding:10px; margin-bottom:10px; border:1px solid #ccc; background:#f9f9f9'>
                    <b>Clause Type:</b> {tag}<br>
                    <b>Clause:</b> {clause}<br>
                    <b>Explanation:</b> {explanation}
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("✅ No risky clauses found.")

    with st.expander("📄 See Full Extracted Content"):
        st.text_area("Document Text", st.session_state["raw_text"], height=300)
