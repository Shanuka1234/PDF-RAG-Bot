import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma 

PERSIST_DIR = "./chroma_store"

def load_vector_store(uploaded_files):
    from pdf_handler import save_uploaded_files 
    
    paths = save_uploaded_files(uploaded_files)
    docs = []

    for file_path in paths:
        if os.path.exists(file_path):
            loader = PyPDFLoader(file_path)
            docs.extend(loader.load())
    
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    texts = splitter.split_documents(docs)

    embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2") 
   
    # දත්ත ගබඩාව පූරණය කිරීම හෝ අලුතින් සෑදීම
    if os.path.exists(PERSIST_DIR) and os.listdir(PERSIST_DIR):
        vector_store = Chroma(
            persist_directory=PERSIST_DIR, 
            embedding_function=embedding
        )
        if texts:
            vector_store.add_documents(texts)
    else:
        vector_store = Chroma.from_documents(
            documents=texts, 
            embedding=embedding, 
            persist_directory=PERSIST_DIR
        )
    
    return vector_store