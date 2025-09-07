# -*- coding: utf-8 -*-
"""
Streamlit Home page for the Kitab Search application.
"""

import streamlit as st

# --- Page Config ---
st.set_page_config(
    layout="wide",
    page_title="Kitab Search Home",
    page_icon="🏠"
)

# --- Home Page Content ---
st.title("Welcome to Kitab Search 📚")

st.markdown(
    """
This application allows you to upload, manage, and interact with digital copies of classical Islamic texts (Kitabs).

**Features:**

*   **🗄️ Document Management:** Upload PDF documents, monitor their processing status (metadata extraction, chunking, Q&A generation), and initiate processing.
*   **📖 Corpus Viewer:** Examine the processed text chunks and the multiple-choice questions generated for each chunk.
*   **💬 Chat with Document:** Engage in a question-answering session with specific documents, leveraging the processed content.

**Technology Stack:**

*   **Frontend:** Streamlit
*   **Backend:** FastAPI
*   **Core Processing:** LlamaIndex, PyMuPDF (fitz)
*   **AI/ML:** Google Vertex AI (Gemini for text generation/analysis, Embedding models)
*   **Database:** PostgreSQL with pgvector

**Getting Started:**

1.  Navigate to the **🗄️ Document Management** page using the sidebar.
2.  Upload your PDF documents.
3.  Click the **Process** button for each uploaded document.
4.  Once processing is complete (status shows ✅ Completed), you can:
    *   Click **📖 View Corpus** to see the chunks and generated Q&A.
    *   Click **💬 Chat** to ask questions about the document.

---
"""
)

st.info("Use the sidebar navigation to access different features.")
