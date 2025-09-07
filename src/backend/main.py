# -*- coding: utf-8 -*-
"""
FastAPI backend application for the document processing and querying UI.
"""

import os
import sys # Ensure sys is imported early
import logging
import shutil
import json
from typing import List, Dict, Any, Optional # Ensure Optional is imported


from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks, Path, Depends
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
from sqlalchemy.orm import Session

import pipeline
import crud
import database

# --- Basic Setup ---
log = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    stream=sys.stdout
)

# --- Constants ---
# Define the upload directory relative to this file's location
UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True) # Ensure upload directory exists

# --- Pydantic Models ---
class DocumentStatus(BaseModel):
    filename: str
    status: str # e.g., "uploaded", "processing", "completed", "error"
    error_message: Optional[str] = None

    class Config:
        orm_mode = True


class CorpusNode(BaseModel):
    node_id: str
    text: str
    metadata: Dict[str, Any]

class ProcessRequest(BaseModel):
    field: str = Field(..., description="The academic field or category of the document.")
    subject: str = Field(..., description="The specific subject or topic of the document.")

class ChatQuery(BaseModel):
    query: str = Field(..., description="The user's query string")

class ChatResponse(BaseModel):
    response: str
    source_nodes: Optional[List[Dict]] = None # Or a more specific Pydantic model for nodes


llm_instance = None
embed_instance = None


# --- Startup Event ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    global llm_instance, embed_instance
    log.info("Starting up API...")
    try:
        # Initialize database first
        database.init_db()

        pipeline.setup_vertexai()
        llm_instance, embed_instance = pipeline.setup_llm_and_embed()
        if not llm_instance or not embed_instance:
            log.critical("❌ FATAL: Failed to initialize LLM or Embedding model.")
            raise RuntimeError("Failed to initialize LLM or Embedding model.")

        pipeline.check_db_connection()
        # Startup status sync is no longer needed as DB is the source of truth
        log.info("Startup initialization complete.")

        yield
    except Exception as e:
        log.critical(f"❌ FATAL: Startup initialization failed: {e}", exc_info=True)
        pass

    log.info("Shutting down API...")
    pass

# --- FastAPI App ---
app = FastAPI(
    title="Kitab Search Backend",
    description="API for uploading, processing, and querying documents.",
    version="0.1.0",
    lifespan=lifespan, # Attach the lifespan context manager
)

# --- CORS Middleware ---
# This allows the frontend (or any other client) to make requests to the backend.
# Replace "http://localhost:3000" with the actual origin of your frontend if it's different.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

# --- Helper Functions ---
def background_process_document(filename: str, field: str, subject: str):
    """Wrapper for running process_document in the background."""
    # Background tasks should manage their own DB session
    db = database.SessionLocal()
    try:
        file_path = os.path.join(UPLOAD_DIR, filename)
        log.info(f"Background task started for processing: {filename}")
        crud.create_or_update_document_status(db, filename=filename, status="processing")

        # Pass the globally stored instances
        if not llm_instance or not embed_instance:
             log.error("LLM or Embedding model not initialized globally. Cannot process.")
             raise ValueError("LLM/Embedding models not ready.")
        
        pipeline.process_document(llm_instance, embed_instance, file_path, field, subject)
        
        # Update status based on pipeline result
        crud.create_or_update_document_status(db, filename=filename, status="completed")
        log.info(f"Background task completed successfully for: {filename}")

    except FileNotFoundError:
        log.error(f"Background task error: File not found {filename}")
        crud.create_or_update_document_status(db, filename=filename, status="error", error_message="File not found during processing.")
    except Exception as e:
        log.exception(f"Background task failed for {filename}: {e}")
        crud.create_or_update_document_status(db, filename=filename, status="error", error_message=str(e))
    finally:
        db.close()


# --- API Endpoints ---

@app.post("/upload/", response_model=DocumentStatus)
async def upload_document(file: UploadFile = File(...), db: Session = Depends(database.get_db)):
    """
    Accepts a PDF file upload, saves it, and returns its initial status.
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Invalid file type. Only PDF files are accepted.")

    file_path = os.path.join(UPLOAD_DIR, file.filename)
    log.info(f"Receiving file: {file.filename}")

    # Overwrite if exists
    if os.path.exists(file_path):
        log.warning(f"File {file.filename} already exists. Overwriting.")

    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        log.info(f"File saved successfully to: {file_path}")
        # Update status in DB
        status = crud.create_or_update_document_status(db, filename=file.filename, status="uploaded")
        return status
    except Exception as e:
        log.error(f"Error saving file {file.filename}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Could not save file: {e}")
    finally:
        file.file.close()


@app.post("/process/{filename}", response_model=DocumentStatus)
async def trigger_processing(
    process_request: ProcessRequest,
    filename: str = Path(..., description="The name of the file to process (must exist in uploads)"),
    background_tasks: BackgroundTasks = BackgroundTasks(),
    db: Session = Depends(database.get_db)
):
    """
    Triggers the document processing pipeline for a previously uploaded file.
    Runs the processing in the background.
    """
    file_path = os.path.join(UPLOAD_DIR, filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail=f"File not found in uploads: {filename}")

    current_status = crud.get_document_status(db, filename)
    if current_status and current_status.status == "processing":
         raise HTTPException(status_code=409, detail=f"File '{filename}' is already being processed.")

    log.info(f"Adding background task to process: {filename} with Field: {process_request.field}, Subject: {process_request.subject}")
    background_tasks.add_task(
        background_process_document,
        filename=filename,
        field=process_request.field,
        subject=process_request.subject
    )

    # Return status indicating processing has started
    status = crud.create_or_update_document_status(db, filename=filename, status="processing")
    return status


@app.get("/documents/", response_model=List[DocumentStatus])
async def list_documents(db: Session = Depends(database.get_db)):
    """
    Lists all known documents (uploaded or processed) and their current status from the database.
    """
    # The database is now the single source of truth for status.
    # We can optionally sync files on disk that are not in the DB yet.
    try:
        uploaded_files = {f for f in os.listdir(UPLOAD_DIR) if os.path.isfile(os.path.join(UPLOAD_DIR, f))}
        db_files = {s.filename for s in crud.get_all_document_statuses(db)}
        
        new_files = uploaded_files - db_files
        for filename in new_files:
            log.info(f"Found new file '{filename}' in uploads, adding to DB with 'uploaded' status.")
            crud.create_or_update_document_status(db, filename=filename, status="uploaded")

    except Exception as e:
        log.error(f"Could not sync upload directory with DB: {e}")

    statuses = crud.get_all_document_statuses(db)
    return sorted(statuses, key=lambda s: s.filename)


@app.get("/corpus/{filename}", response_model=List[CorpusNode])
async def get_document_corpus(
    filename: str = Path(..., description="The name of the processed document"),
    db: Session = Depends(database.get_db)
):
    """
    Retrieves the chunked text and associated metadata (including Q&A)
    for a specific processed document.
    """
    status = crud.get_document_status(db, filename)
    if not status or status.status != "completed":
        status_str = status.status if status else "unknown"
        raise HTTPException(status_code=404, detail=f"Document '{filename}' not found or not successfully processed. Status: {status_str}")

    try:
        nodes_data_str = pipeline.get_nodes_for_document(filename)
        nodes_data = json.loads(nodes_data_str)
        # Convert dicts to Pydantic models for validation and response consistency
        return [CorpusNode(**node_data) for node_data in nodes_data]
    except Exception as e:
        log.error(f"Error retrieving corpus for {filename}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Could not retrieve corpus: {e}")


@app.post("/chat/{filename}", response_model=ChatResponse)
async def chat_with_document(
    query: ChatQuery,
    filename: str = Path(..., description="The name of the processed document to chat with"),
    db: Session = Depends(database.get_db)
):
    """
    Receives a user query and returns a response generated by querying
    the specified document's index.
    """
    status = crud.get_document_status(db, filename)
    if not status or status.status != "completed":
        status_str = status.status if status else "unknown"
        raise HTTPException(status_code=404, detail=f"Document '{filename}' not found or not successfully processed. Status: {status_str}")

    try:
        log.info(f"Getting query engine filtered for: {filename}")
        # Pass the globally stored instances
        if not llm_instance or not embed_instance:
             log.error("LLM or Embedding model not initialized globally. Cannot chat.")
             raise ValueError("LLM/Embedding models not ready.")
        query_engine = pipeline.get_query_engine(llm_instance, embed_instance, filter_source_file=filename)
        log.info(f"Executing query: '{query.query}'")
        response = await query_engine.aquery(query.query) # Use async query if available/needed

        # Prepare response
        source_nodes_data = []
        if hasattr(response, 'source_nodes'):
            for sn in response.source_nodes:
                 source_nodes_data.append({
                     "node_id": sn.node.node_id,
                     "score": sn.score,
                     "text_preview": sn.node.get_content()[:200] + "...", # Preview
                     "metadata": sn.node.metadata,
                 })

        return ChatResponse(
            response=str(response),
            source_nodes=source_nodes_data
        )
    except Exception as e:
        log.error(f"Error during chat query for {filename}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error processing chat query: {e}")


@app.delete("/documents/{filename}", status_code=200)
async def delete_document(
    filename: str = Path(..., description="The name of the document to delete"),
    db: Session = Depends(database.get_db)
):
    """
    Deletes a document and all its associated data, including the file,
    its status record, and all indexed nodes in the vector store.
    """
    log.info(f"Received request to delete document: {filename}")

    # 1. Delete nodes from vector store
    try:
        pipeline.delete_document(filename)
    except Exception as e:
        # Log the error but proceed, as we still want to delete the file and status
        log.error(f"Error deleting nodes from vector store for '{filename}': {e}", exc_info=True)
        # Depending on desired behavior, you could raise an HTTPException here
        # For now, we'll allow the deletion to continue

    # 2. Delete status record from the database
    crud.delete_document_status(db, filename)

    # 3. Delete the physical file
    file_path = os.path.join(UPLOAD_DIR, filename)
    if os.path.exists(file_path):
        try:
            os.remove(file_path)
            log.info(f"Successfully deleted physical file: {file_path}")
        except OSError as e:
            # If file deletion fails, we should raise an error as it's a significant issue
            log.error(f"Error deleting file {file_path}: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=f"Failed to delete file: {e}")
    else:
        log.warning(f"File not found at {file_path}, but proceeding with deletion of DB records.")

    return {"message": f"Document '{filename}' and all associated data have been deleted."}


# --- Optional: Add root endpoint for health check ---
@app.get("/", include_in_schema=False)
async def read_root():
    return RedirectResponse(url="/docs")


# --- For running directly with uvicorn (mainly for development) ---
if __name__ == "__main__":
    import uvicorn
    import sys
    # Ensure the backend directory is in sys.path if running directly
    # This might not be needed depending on how uvicorn is launched
    # current_dir = os.path.dirname(os.path.abspath(__file__))
    # if current_dir not in sys.path:
    #    sys.path.append(current_dir)

    log.info("Starting Uvicorn server directly...")
    # Reload=True is useful for development
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True, log_level="info")
