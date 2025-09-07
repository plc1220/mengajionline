# -*- coding: utf-8 -*-
"""
Streamlit page for managing document sources: uploading, viewing status, and triggering processing.
"""
import sys
import os
import streamlit as st
import asyncio
import logging
import uuid


import utils as utils

# --- Page Config ---
st.set_page_config(
    page_title="Document Management",
    page_icon="🗄️",
    layout="wide"
)

# --- Logging ---
log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')


# --- Helper Functions ---
def get_status_emoji(status: str) -> str:
    """Returns an emoji corresponding to the document status."""
    status_map = {
        "uploaded": "📥",
        "processing": "⏳",
        "completed": "✅",
        "error": "❌",
        "unknown": "❓",
    }
    return status_map.get(status, "❓")


# --- Main Page Logic ---
async def main():
    st.title("🗄️ Document Management")

    # --- File Upload Section ---
    st.subheader("Upload New Documents")
    uploaded_files = st.file_uploader(
        "Choose PDF files to upload",
        type="pdf",
        accept_multiple_files=True,
        key="file_uploader"
    )

    if uploaded_files:
        st.write(f"Attempting to upload {len(uploaded_files)} file(s)...")
        upload_tasks = [utils.upload_document(file) for file in uploaded_files]
        results = await asyncio.gather(*upload_tasks)

        success_count = sum(1 for r in results if r is not None)
        fail_count = len(results) - success_count

        if success_count > 0:
            st.success(f"Successfully uploaded {success_count} file(s).")
        if fail_count > 0:
            # Errors are shown within the utils functions via st.error
            st.warning(f"Failed to upload {fail_count} file(s). Check errors above.")

        # Clear the uploader and rerun to refresh the list
        # Clear the list of uploaded files by reinitializing the key
        st.session_state.file_uploader_key = str(uuid.uuid4())
        st.rerun() # Rerun the script to refresh the document list

    st.divider()

    # --- Document List Section ---
    st.subheader("Manage Documents")

    if st.button("🔄 Refresh List"):
        st.rerun()

    documents = await utils.get_documents()

    if not documents:
        st.info("No documents found. Upload some PDF files to get started.")
        return # Stop here if no documents

    st.write(f"Found {len(documents)} documents.")

    # Display documents in columns for better layout
    col1, col2, col3, col4 = st.columns([3, 1, 2, 1]) # Filename, Status, Actions, Delete

    with col1:
        st.markdown("**Filename**")
    with col2:
        st.markdown("**Status**")
    with col3:
        st.markdown("**Actions**")
    with col4:
        st.markdown("**Delete**")


    st.markdown("---") # Separator line

    for doc in documents:
        filename = doc.get("filename", "N/A")
        status = doc.get("status", "unknown")
        error_msg = doc.get("error_message")
        status_display = f"{get_status_emoji(status)} {status.capitalize()}"

        col1, col2, col3, col4 = st.columns([3, 1, 2, 1])

        with col1:
            st.write(filename)
            if status == "error" and error_msg:
                with st.expander("Show Error Details"):
                    st.error(error_msg)

        with col2:
            st.write(status_display)

        with col3:
            # Create a container for inputs and buttons
            with st.container():
                if status in ["uploaded", "error"]:
                    input_cols = st.columns(2)
                    # Use session state to store input values
                    st.session_state.doc_inputs[filename]['field'] = input_cols[0].text_input(
                        "Field", key=f"field_{filename}", value=st.session_state.doc_inputs[filename]['field']
                    )
                    st.session_state.doc_inputs[filename]['subject'] = input_cols[1].text_input(
                        "Subject", key=f"subject_{filename}", value=st.session_state.doc_inputs[filename]['subject']
                    )

                action_cols = st.columns(4) # Add one more column for delete

                # Process Button
                show_process = status in ["uploaded", "error"]
                process_disabled = status == "processing"
                if action_cols[0].button("⚙️ Process", key=f"proc_{filename}", disabled=not show_process or process_disabled, use_container_width=True):
                    field = st.session_state.doc_inputs[filename]['field']
                    subject = st.session_state.doc_inputs[filename]['subject']
                    if not field or not subject:
                        st.warning("Please provide both a Field and a Subject before processing.")
                    else:
                        st.info(f"Requesting processing for {filename}...")
                        result = await utils.trigger_processing(filename, field, subject)
                        if result:
                            st.rerun()

                # View Corpus Button
                show_view = status == "completed"
                if action_cols[1].button("📖 View", key=f"view_{filename}", disabled=not show_view, use_container_width=True):
                    st.session_state['selected_document'] = filename
                    st.switch_page("pages/2_Corpus_Viewer.py")

                # Chat Button
                show_chat = status == "completed"
                if action_cols[2].button("💬 Chat", key=f"chat_{filename}", disabled=not show_chat, use_container_width=True):
                    st.session_state['selected_документ'] = filename
                    st.switch_page("pages/3_Chat_with_Document.py")

                # Delete Button
                if action_cols[3].button("🗑️", key=f"del_{filename}", use_container_width=True):
                    if 'confirm_delete' not in st.session_state:
                        st.session_state.confirm_delete = {}
                    st.session_state.confirm_delete[filename] = True

            # Confirmation dialog for delete
            if st.session_state.get('confirm_delete', {}).get(filename):
                st.warning(f"Are you sure you want to delete **{filename}** and all its data?")
                c1, c2 = st.columns(2)
                if c1.button("Yes, Delete", key=f"conf_del_{filename}", use_container_width=True):
                    result = await utils.delete_document(filename)
                    if result:
                        del st.session_state.confirm_delete[filename]
                        st.rerun()
                if c2.button("Cancel", key=f"canc_del_{filename}", use_container_width=True):
                    del st.session_state.confirm_delete[filename]
                    st.rerun()



        st.markdown("---") # Separator line


# --- Run Async Main ---
if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as e:
        log.error(f"An error occurred in the main async loop: {e}", exc_info=True)
        st.error(f"An unexpected error occurred: {e}")
