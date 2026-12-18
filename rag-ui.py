
import streamlit as st
import os
import tempfile

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS


# ==========================================
# 1. CONFIGURATION
# ==========================================

load_dotenv()

st.set_page_config(
    page_title="PDF Detective HQ",
    page_icon="🕵️",
    layout="wide"
)

# ==========================================
# 2. FUN THEME - UI STYLING ONLY
# ==========================================

st.markdown("""
<style>

.stApp {
    background:
        radial-gradient(circle at top right,
        #26365c 0%, transparent 35%),
        linear-gradient(135deg, #0b1020, #15142a);
    color: #f8fafc;
}

.block-container {
    max-width: 1100px;
    padding-top: 2.5rem;
    padding-bottom: 4rem;
}

[data-testid="stHeader"] {
    background: transparent;
}

.hero {
    background: linear-gradient(120deg, #202c4a, #32204b);
    padding: 35px;
    border-radius: 22px;
    border: 1px solid #56638b;
    margin-bottom: 30px;
    box-shadow: 0 10px 35px rgba(0,0,0,0.25);
}

.hero-tag {
    color: #5eead4;
    font-size: 13px;
    font-weight: bold;
    letter-spacing: 2px;
}

.hero h1 {
    color: #fbbf24;
    font-size: 42px;
    margin-bottom: 10px;
}

.hero p {
    color: #dce7f5;
    font-size: 17px;
}

.hero-footer {
    color: #a5b4fc;
    font-size: 13px;
    margin-top: 18px;
}

.section-heading {
    color: #fbbf24;
    font-size: 24px;
    font-weight: bold;
    margin-top: 22px;
    margin-bottom: 12px;
}

.info-card {
    background: #1b2640;
    border: 1px solid #465579;
    border-radius: 16px;
    padding: 20px;
    margin: 12px 0;
}

.info-card h4 {
    color: #5eead4;
    margin-bottom: 8px;
}

.info-card p {
    color: #dce7f5;
    margin: 0;
}

div[data-testid="stFileUploaderDropzone"] {
    background: #1b2640;
    border: 2px dashed #7184b5;
    border-radius: 16px;
}

div[data-testid="stFileUploaderDropzone"] p {
    color: #dce7f5;
}

.stButton > button {
    background: linear-gradient(90deg, #eab308, #f97316);
    color: #171717;
    font-weight: bold;
    border: none;
    border-radius: 12px;
    padding: 12px 24px;
    min-height: 45px;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #facc15, #fb923c);
    color: #111827;
    border: none;
    transform: translateY(-2px);
}

.stButton > button:disabled {
    background: #475569;
    color: #cbd5e1;
}

.stTextInput input {
    background: #1b2640;
    color: white;
    border: 1px solid #7184b5;
    border-radius: 12px;
}

.stTextInput input:focus {
    border-color: #5eead4;
    box-shadow: 0 0 0 1px #5eead4;
}

div[data-testid="stAlert"] {
    border-radius: 14px;
}

h2, h3 {
    color: #fbbf24 !important;
}

hr {
    border-color: #465579;
}

.stCaption {
    color: #a5b4fc;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. API KEY CHECK
# ==========================================

if not os.getenv("OPENAI_API_KEY"):
    st.error("🚨 Detective! Your OpenAI API key is missing.")
    st.stop()



# ==========================================
# 4. APPLICATION HEADER
# ==========================================

st.markdown(
    '<div class="hero">'
    '<div class="hero-tag">🕵️ TOP SECRET · DOCUMENT INVESTIGATION UNIT</div>'
    '<h1>PDF Detective HQ</h1>'
    '<p>Got a mountain of PDFs? Don’t read them all... interrogate them! 😎</p>'
    '<div class="hero-footer">'
    'Your documents have answers. Our job is to find them.'
    '</div>'
    '</div>',
    unsafe_allow_html=True
)


# ==========================================
# 5. UPLOAD MULTIPLE PDF DOCUMENTS
# ==========================================

st.markdown(
    '<div class="section-heading">📂 Case File Submission</div>',
    unsafe_allow_html=True
)

st.write("Upload your PDF suspects below. No document can escape! 😂")

uploaded_files = st.file_uploader(
    "Choose your PDF suspects",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:

    st.success(
        f"🗂️ {len(uploaded_files)} PDF suspect(s) ready for investigation!"
    )

    with st.expander("👀 View uploaded suspects"):
        for index, pdf_file in enumerate(uploaded_files, start=1):
            st.write(f"{index}. 📄 {pdf_file.name}")


# ==========================================
# 6. BUILD THE VECTOR DATABASE
# ==========================================

if st.button(
    "🧠 Train the Detective's Brain",
    disabled=not uploaded_files
):

    all_chunks = []

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    with st.spinner("🔍 Interrogating PDFs... Please hold!"):
        
        for uploaded_file in uploaded_files:

            with tempfile.NamedTemporaryFile(
                delete=False, suffix=".pdf"
            ) as temp_file:

                temp_file.write(uploaded_file.getvalue())
                temp_path = temp_file.name

            try:
                loader = PyPDFLoader(temp_path)
                documents = loader.load()

                for doc in documents:

                    doc.metadata["source"] = uploaded_file.name

                    doc.metadata["page_number"] = (
                        doc.metadata.get("page", 0) + 1
                    )

                chunks = text_splitter.split_documents(documents)

                all_chunks.extend(chunks)

            finally:
                os.remove(temp_path)

        if not all_chunks:

            st.error(
                "😵 No readable text found! "
                "These PDFs are keeping their secrets."
            )

        else:

            embeddings = OpenAIEmbeddings()

            st.session_state.store = FAISS.from_documents(
                all_chunks,
                embeddings
            )

            st.session_state.chunk_count = len(all_chunks)

            st.success(
                f"🎉 Investigation started! "
                f"Successfully indexed {len(all_chunks)} chunks!"
            )


# ==========================================
# 7. KNOWLEDGE BASE STATUS
# ==========================================

if "store" in st.session_state:

    st.divider()

    st.markdown(
        '<div class="section-heading">🧠 Detective Brain Status</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="info-card">
        <h4>✅ Knowledge Base Online</h4>
        <p>
            All uploaded documents are now inside the detective's brain.
            Ask away!
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            label="📚 Total Chunks Indexed",
            value=st.session_state.chunk_count
        )

    with col2:
        st.metric(
            label="🧠 Database Status",
            value="READY ✅"
        )


# ==========================================
# 8. ASK QUESTIONS
# ==========================================

if "store" in st.session_state:

    st.divider()

    st.markdown(
        '<div class="section-heading">🔎 Interrogation Room</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Ask anything about your documents. "
        "The detective is listening... 👂"
    )

    question = st.text_input(
        "What mystery should we solve today?",
        placeholder="Example: What are the top SEO trends in 2026?"
    )

    if st.button(
        "🕵️ Solve the Mystery",
        disabled=not question.strip()
    ):

        with st.spinner(
            "🤔 Detective is searching for clues..."
        ):

            retriever = st.session_state.store.as_retriever(
                search_kwargs={"k": 4}
            )

            relevant_docs = retriever.invoke(question)

            if not relevant_docs:

                st.warning(
                    "🤷 No useful clues found in the documents!"
                )

            else:

                context = ""
                sources = []

                for doc in relevant_docs:

                    filename = doc.metadata.get(
                        "source", "Unknown"
                    )

                    page = doc.metadata.get(
                        "page_number",
                        doc.metadata.get("page", "Unknown")
                    )

                    context += (
                        f"\nSource: {filename}, Page: {page}\n"
                        f"Content: {doc.page_content}\n"
                    )

                    sources.append((filename, page))

                llm = ChatOpenAI(
                    model="gpt-4o-mini",
                    temperature=0
                )

                prompt = f"""
                You are a helpful assistant.

                Answer the user's question using ONLY
                the information provided in the context.

                If the documents contain conflicting information,
                clearly mention the disagreement and identify
                the different sources.

                If the answer is not available in the context,
                say that the uploaded documents do not contain
                enough information to answer.

                Context:
                {context}

                Question:
                {question}

                Answer:
                """

                response = llm.invoke(prompt)

                st.markdown(
                    '<div class="section-heading">🎯 Detective Findings</div>',
                    unsafe_allow_html=True
                )

                with st.container(border=True):

                    st.markdown("### 💡 Mystery Solved!")

                    st.write(response.content)

                st.markdown(
                    '<div class="section-heading">📁 Evidence Locker</div>',
                    unsafe_allow_html=True
                )

                for filename, page in dict.fromkeys(sources):

                    st.caption(
                        f"📄 {filename} — Page {page}"
                    )

                st.success(
                    "✅ Case investigated! "
                    "Check the evidence above to verify the answer."
                )



# ==========================================
# 9. FOOTER
# ==========================================

st.markdown(
    '<div style="text-align:center; padding:20px; color:#a5b4fc;">'
    '<strong>🕵️ PDF Detective HQ</strong>'
    '<p>Powered by Python · LangChain · FAISS · OpenAI</p>'
    '<em>We don’t judge your PDFs. We interrogate them. 😂</em>'
    '</div>',
    unsafe_allow_html=True
)

