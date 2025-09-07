# -*- coding: utf-8 -*-
"""
Streamlit page for chatting with a specific processed document.
"""
import sys
import os
import streamlit as st
import asyncio
import logging

# Removed sys.path manipulation

import utils # utils.py is now in the same directory

# --- Page Config ---
st.set_page_config(
    page_title="Chat with Document",
    page_icon="💬",
    layout="wide"
)

# --- Logging ---
log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

# --- Main Page Logic ---
async def main():
    st.title("💬 Chat with Document")

    # --- Check for Selected Document ---
    if 'selected_document' not in st.session_state or not st.session_state['selected_document']:
        st.warning("No document selected. Please select a document from the 'Document Management' page first.")
        if st.button("Go to Document Management"):
            st.switch_page("pages/1_Data_Sources.py") # Renamed
        return

    filename = st.session_state['selected_document']
    st.header(f"Chatting with: `{filename}`")

    # --- Initialize Chat History ---
    if "messages" not in st.session_state:
        st.session_state.messages = []
    # Ensure messages are associated with the current document
    if "chat_document" not in st.session_state or st.session_state.chat_document != filename:
        st.session_state.messages = []
        st.session_state.chat_document = filename
        st.info(f"Starting new chat session for {filename}.")

    # --- Display Chat History ---
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "sources" in message and message["sources"]:
                 with st.expander("Show Sources"):
                      st.json(message["sources"])


    # --- Chat Input ---
    if prompt := st.chat_input("Ask a question about the document..."):
        # Add user message to state and display
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Call backend API and display response
        with st.spinner("Thinking..."):
            response_data = await utils.post_chat_query(filename, prompt)

            if response_data:
                response_text = response_data.get("response", "Sorry, I couldn't get a response.")
                source_nodes = response_data.get("source_nodes", [])

                # Add assistant message to state and display
                assistant_message = {
                    "role": "assistant",
                    "content": response_text,
                    "sources": source_nodes # Store sources with the message
                }
                st.session_state.messages.append(assistant_message)

                with st.chat_message("assistant"):
                    st.markdown(response_text)
                    if source_nodes:
                        with st.expander("Show Sources"):
                             st.json(source_nodes)

            else:
                # Error is displayed by utils.post_chat_query
                # Optionally add an error message to chat history
                st.session_state.messages.append({"role": "assistant", "content": "Error: Could not get response from backend."})
                with st.chat_message("assistant"):
                     st.error("Error: Could not get response from backend.")


# --- Run Async Main ---
if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as e:
        log.error(f"An error occurred on the Chat page: {e}", exc_info=True)
        st.error(f"An unexpected error occurred: {e}")
