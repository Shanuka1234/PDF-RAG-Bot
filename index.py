import os
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader

from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

# Load env variables
load_dotenv()

st.set_page_config(page_title="PDF RAG Bot", layout="centered")
st.title("📄 PDF Chatbot (RAG)")

# File upload
pdf_file = st.file_uploader("Upload a PDF", type=["pdf"])

# Initialize embeddings
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

if pdf_file:
    # Read PDF
    reader = PdfReader(pdf_file)
    text = ""

    for page in reader.pages:
        text += page.extract_text() or ""

    # Split text
    splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=800,
        chunk_overlap=100
    )
    chunks = splitter.split_text(text)

    # Create vector store
    vector_store = FAISS.from_texts(chunks, embeddings)
    retriever = vector_store.as_retriever()

    # LLM
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        groq_api_key=os.getenv(KEY),
        temperature=0.2
    )

    # Prompt
    prompt = PromptTemplate.from_template("""
    Answer the question using ONLY the context below.

    Context:
    {context}

    Question:
    {question}
    """)

    # Question input
    question = st.text_input("Ask a question about the PDF")

    if question:
        docs = retriever.invoke(question)
        context = "\n".join(d.page_content for d in docs)

        response = llm.invoke(
            prompt.format(context=context, question=question)
        )

        st.subheader("Answer")
        st.write(response.content)
