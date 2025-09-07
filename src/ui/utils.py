# -*- coding: utf-8 -*-
"""
Utility functions for the Streamlit UI to interact with the FastAPI backend.
"""

import os
import requests
import streamlit as st
import logging
from typing import List, Dict, Any, Optional
import httpx

log = logging.getLogger(__name__)

# --- Configuration ---
# Assuming the backend runs on localhost:8000
# In a real deployment, this should be configurable (e.g., via environment variables)
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

# --- API Client ---
# Use httpx.AsyncClient for asynchronous requests
# Set timeouts to avoid hanging indefinitely


# --- API Interaction Functions ---

async def upload_document(uploaded_file) -> Optional[Dict[str, Any]]:
    """Uploads a file to the backend."""
    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
    try:
        async with httpx.AsyncClient(base_url=BACKEND_URL, timeout=30.0) as client:
            response = await client.post("/upload/", files=files)
            response.raise_for_status() # Raise HTTPError for bad responses (4xx or 5xx)
            return response.json()
    except httpx.HTTPStatusError as e:
        log.error(f"HTTP error uploading {uploaded_file.name}: {e.response.status_code} - {e.response.text}")
        st.error(f"Error uploading {uploaded_file.name}: {e.response.status_code} - {e.response.text}")
    except httpx.RequestError as e:
        log.error(f"Network error uploading {uploaded_file.name}: {e}")
        st.error(f"Network error uploading {uploaded_file.name}: Check if the backend is running.")
    except Exception as e:
        log.error(f"Unexpected error uploading {uploaded_file.name}: {e}", exc_info=True)
        st.error(f"An unexpected error occurred during upload: {e}")
    return None

async def trigger_processing(filename: str, field: str, subject: str) -> Optional[Dict[str, Any]]:
    """Triggers the processing pipeline for a file with field and subject metadata."""
    payload = {"field": field, "subject": subject}
    try:
        async with httpx.AsyncClient(base_url=BACKEND_URL, timeout=30.0) as client:
            response = await client.post(f"/process/{filename}", json=payload)
            response.raise_for_status()
            return response.json()
    except httpx.HTTPStatusError as e:
        log.error(f"HTTP error triggering processing for {filename}: {e.response.status_code} - {e.response.text}")
        st.error(f"Error processing {filename}: {e.response.status_code} - {e.response.text}")
    except httpx.RequestError as e:
        log.error(f"Network error triggering processing for {filename}: {e}")
        st.error(f"Network error processing {filename}: Check if the backend is running.")
    except Exception as e:
        log.error(f"Unexpected error triggering processing for {filename}: {e}", exc_info=True)
        st.error(f"An unexpected error occurred during processing trigger: {e}")
    return None

async def get_documents() -> List[Dict[str, Any]]:
    """Fetches the list of documents and their statuses."""
    try:
        async with httpx.AsyncClient(base_url=BACKEND_URL, timeout=30.0) as client:
            response = await client.get("/documents/")
            response.raise_for_status()
            return response.json()
    except httpx.HTTPStatusError as e:
        log.error(f"HTTP error fetching document list: {e.response.status_code} - {e.response.text}")
        st.error(f"Error fetching document list: {e.response.status_code} - {e.response.text}")
    except httpx.RequestError as e:
        log.error(f"Network error fetching document list: {e}")
        st.error(f"Network error fetching document list: Check if the backend is running.")
    except Exception as e:
        log.error(f"Unexpected error fetching document list: {e}", exc_info=True)
        st.error(f"An unexpected error occurred fetching document list: {e}")
    return [] # Return empty list on error

async def get_corpus(filename: str) -> List[Dict[str, Any]]:
    """Fetches the corpus (nodes) for a specific document asynchronously."""
    import urllib.parse
    request_url = f"/corpus/{urllib.parse.quote(filename)}"
    log.info(f"Attempting to fetch corpus for filename: '{filename}'")
    log.info(f"Requesting relative URL: {request_url}")
    try:
        async with httpx.AsyncClient(base_url=BACKEND_URL, timeout=30.0) as client:
            # Use the shared httpx client instance
            response = await client.get(request_url) # Pass relative path
            response.raise_for_status()
            log.info(f"Successfully fetched corpus for '{filename}'. Status: {response.status_code}")
            return response.json()
    except httpx.HTTPStatusError as e:
        log.error(f"HTTP error fetching corpus for '{filename}': {e.response.status_code} - {e.response.text}")
        st.error(f"Error fetching corpus for '{filename}': {e.response.status_code} - {e.response.text}")
    except httpx.RequestError as e:
        # This catches network errors and URL parsing/validation errors within httpx
        log.error(f"Network/URL request error fetching corpus for '{filename}': {e}", exc_info=True) # Log full traceback
        st.error(f"Network/URL error fetching corpus for '{filename}': Check backend connection or URL format. Error details: {e}")
    except Exception as e:
        log.error(f"Unexpected error fetching corpus for '{filename}': {e}", exc_info=True)
        st.error(f"An unexpected error occurred fetching corpus for '{filename}': {e}")
    return [] # Return empty list on error

async def post_chat_query(filename: str, query: str) -> Optional[Dict[str, Any]]:
    """Sends a chat query to the backend for a specific document."""
    payload = {"query": query}
    try:
        async with httpx.AsyncClient(base_url=BACKEND_URL, timeout=60.0) as client: # Longer timeout for chat
            response = await client.post(f"/chat/{filename}", json=payload)
            response.raise_for_status()
            return response.json()
    except httpx.HTTPStatusError as e:
        log.error(f"HTTP error during chat for {filename}: {e.response.status_code} - {e.response.text}")
        st.error(f"Error during chat: {e.response.status_code} - {e.response.text}")
    except httpx.RequestError as e:
        log.error(f"Network error during chat for {filename}: {e}")
        st.error(f"Network error during chat: Check if the backend is running.")
    except Exception as e:
        log.error(f"Unexpected error during chat for {filename}: {e}", exc_info=True)
        st.error(f"An unexpected error occurred during chat: {e}")
    return None


async def delete_document(filename: str) -> bool:
    """Deletes a document from the backend."""
    try:
        async with httpx.AsyncClient(base_url=BACKEND_URL, timeout=30.0) as client:
            response = await client.delete(f"/documents/{filename}")
            response.raise_for_status()
            st.success(f"Successfully initiated deletion for '{filename}'.")
            return True
    except httpx.HTTPStatusError as e:
        log.error(f"HTTP error deleting {filename}: {e.response.status_code} - {e.response.text}")
        st.error(f"Error deleting {filename}: {e.response.status_code} - {e.response.text}")
    except httpx.RequestError as e:
        log.error(f"Network error deleting {filename}: {e}")
        st.error(f"Network error deleting {filename}: Check if the backend is running.")
    except Exception as e:
        log.error(f"Unexpected error deleting {filename}: {e}", exc_info=True)
        st.error(f"An unexpected error occurred during deletion: {e}")
    return False
