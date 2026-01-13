import streamlit as st
# Langchain නවතම සංස්කරණ සඳහා මෙසේ භාවිතා කරන්න
from langchain_community.vectorstores import Chroma

def inspect_chroma(vector_store):
    st.sidebar.markdown("---")
    st.sidebar.markdown("**🔍 Chroma Vector Store Inspector**")

    # 1. දැනට ඇති ලේඛන ගණන පෙන්වීම
    try:
        doc_count = vector_store._collection.count()
        st.sidebar.success(f"📦 {doc_count} documents in the vector store.")
    except Exception as e:
        st.sidebar.error(f"Could not fetch document count")
        st.sidebar.code(str(e))

    # 2. සෙවුම් කොටස (Query section)
    query = st.sidebar.text_input("Test a query against ChromaDB")

    if query:
        try:
            # නිවැරදි කරන ලද Indentation (ඇතුළට කර ලිවීම)
            results = vector_store.similarity_search(query, k=3)
            st.sidebar.markdown("### 🎯 Top matching contents")
            
            for i, doc in enumerate(results):
                st.sidebar.markdown(f"**Result {i+1}:**")
                st.sidebar.markdown(doc.page_content[:300] + "...")
                st.sidebar.markdown("---")
        except Exception as e:
            st.sidebar.error(f"Error querying ChromaDB")
            st.sidebar.code(str(e))