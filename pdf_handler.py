import streamlit as st
import tempfile

def upload_file():
    # මෙහි වරහන් () වෙනුවට colon (:) භාවිතා කළ යුතුය
    with st.sidebar: 
        st.title("Upload PDF's")
        # Function එකේ නම සහ variable එකේ නම පටලවා නොගැනීමට 'files' ලෙස භාවිතා කරන්න
        files = st.file_uploader("choose file", type=["pdf"], accept_multiple_files=True)
        submit = st.button("submit to db")
    return files, submit

def save_uploaded_files(uploaded_files):
    file_paths = []
    for file in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp:
            temp.write(file.read())
            file_paths.append(temp.name)
    return file_paths