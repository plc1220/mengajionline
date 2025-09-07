# Kitab Search

This application allows you to upload, manage, and interact with digital copies of classical Islamic texts (Kitabs).

## Features

*   **Document Management:** Upload PDF documents, monitor their processing status (metadata extraction, chunking, Q&A generation), and initiate processing.
*   **Corpus Viewer:** Examine the processed text chunks and the multiple-choice questions generated for each chunk.
*   **Chat with Document:** Engage in a question-answering session with specific documents, leveraging the processed content.

## Technology Stack

*   **Frontend:** Streamlit
*   **Backend:** FastAPI
*   **Core Processing:** LlamaIndex, PyMuPDF (fitz)
*   **AI/ML:** Google Vertex AI (Gemini for text generation/analysis, Embedding models)
*   **Database:** PostgreSQL with pgvector

## Getting Started

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/your-username/kitab-search.git
    cd kitab-search
    ```
2.  **Set up the environment:**
    *   Create a `.env` file in the root directory and populate it with the necessary environment variables (see `.env.example`).
3.  **Run the application:**
    ```bash
    docker-compose up --build
    ```
4.  **Access the application:**
    *   **UI:** http://localhost:8501
    *   **Backend API Docs:** http://localhost:8000/docs
