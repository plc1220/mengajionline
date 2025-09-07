# -*- coding: utf-8 -*-
"""
Streamlit page for viewing the corpus (text chunks and Q&A) of a processed document.
"""
import sys
import os
import streamlit as st
import asyncio
import logging
import json

import utils # utils.py is now in the same directory

# --- Page Config ---
st.set_page_config(
    page_title="Corpus Viewer",
    page_icon="📖",
    layout="wide"
)

# --- Logging ---
log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

# --- Main Page Logic ---
async def main():
    st.title("📖 Corpus Viewer")

    # --- Check for Selected Document ---
    if 'selected_document' not in st.session_state or not st.session_state['selected_document']:
        st.warning("No document selected. Please select a document from the 'Document Management' page first.")
        if st.button("Go to Document Management"):
            st.switch_page("pages/1_Data_Sources.py") # Renamed
        return

    filename = st.session_state['selected_document']
    st.header(f"Corpus for: `{filename}`")

    # --- Fetch Corpus Data ---
    with st.spinner(f"Fetching corpus for {filename}..."):
        nodes = await utils.get_corpus(filename)

    if not nodes:
        st.error(f"Could not retrieve corpus for '{filename}'. It might not have been processed correctly or the backend encountered an error.")
        return

    st.info(f"Displaying {len(nodes)} text nodes (chunks).")
    st.divider()

    # --- Display Nodes ---
    for i, node_data in enumerate(nodes):
        node_id = node_data.get("node_id", f"node_{i}")
        node_text = node_data.get("text", "N/A")
        metadata = node_data.get("metadata", {})
        generated_qa = metadata.get("generated_qa", []) # This should be a list of dicts now

        with st.expander(f"**Chunk {i+1}** (Node ID: `{node_id[:8]}...`)", expanded=False):
            st.markdown("**Text:**")
            st.text_area(f"Text_{node_id}", node_text, height=200, disabled=True, label_visibility="collapsed")

            st.markdown("**Generated Q&A:**")
            if isinstance(generated_qa, list) and generated_qa:
                for qa_index, qa_item in enumerate(generated_qa):
                    if isinstance(qa_item, dict):
                        question = qa_item.get("question", "N/A")
                        options = qa_item.get("options", [])
                        correct_answer = qa_item.get("correct_answer", "N/A")

                        st.markdown(f"**Q{qa_index+1}:** {question}")
                        options_str = "\n".join([f"- {opt}" + (" ✅" if opt == correct_answer else "") for opt in options])
                        st.markdown(options_str)
                        st.markdown("---")
                    else:
                        st.warning(f"Q&A item {qa_index+1} is not in the expected format: {qa_item}")
            elif isinstance(generated_qa, str) and generated_qa: # Handle case where it might still be a JSON string
                try:
                    parsed_qa = json.loads(generated_qa)
                    if isinstance(parsed_qa, list):
                         for qa_index, qa_item in enumerate(parsed_qa):
                            if isinstance(qa_item, dict):
                                question = qa_item.get("question", "N/A")
                                options = qa_item.get("options", [])
                                correct_answer = qa_item.get("correct_answer", "N/A")
                                st.markdown(f"**Q{qa_index+1}:** {question}")
                                options_str = "\n".join([f"- {opt}" + (" ✅" if opt == correct_answer else "") for opt in options])
                                st.markdown(options_str)
                                st.markdown("---")
                            else:
                                st.warning(f"Q&A item {qa_index+1} is not in the expected format: {qa_item}")
                    else:
                        st.warning(f"Parsed Q&A data is not a list: {parsed_qa}")
                except json.JSONDecodeError:
                     st.warning(f"Could not parse Q&A data stored as string: {generated_qa}")

            else:
                st.caption("No Q&A generated for this chunk.")

# --- Run Async Main ---
if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as e:
        log.error(f"An error occurred on the Chat page: {e}", exc_info=True)
        st.error(f"An unexpected error occurred: {e}")