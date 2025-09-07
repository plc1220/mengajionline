# -*- coding: utf-8 -*-
"""
Core processing pipeline for document ingestion and querying.
Refactored from poc.py for use with FastAPI backend.
"""

# === Standard Library Imports ===
import os
import json
import logging
import sys
import time
import re
from typing import Optional, List, Dict, Any

# === Environment Variable Loading ===

# === PDF Processing ===
import fitz  # PyMuPDF

# === Database ===
import sqlalchemy
from llama_index.vector_stores.postgres import PGVectorStore
from llama_index.core.vector_stores import VectorStoreQuery, ExactMatchFilter, MetadataFilters

# === LlamaIndex Core ===
from llama_index.core import (
    Document,
    VectorStoreIndex,
    StorageContext,
    Settings,
    QueryBundle,
)
from llama_index.core.schema import MetadataMode, TextNode
from llama_index.core.node_parser import MarkdownNodeParser
from llama_index.core.query_engine import BaseQueryEngine
from llama_index.core.prompts import PromptTemplate

# === LlamaIndex Integrations ===
from google.cloud import aiplatform
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
# from google.genai.types import EmbedContentConfig # Not directly used here
# from llama_index.readers.file import PDFReader # Not needed directly, using fitz

# Removed explicit setting of Settings to None

# --- Basic Setup ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    stream=sys.stdout
)
log = logging.getLogger(__name__)

# --- Prompt Engineering ---
def get_chat_prompt_template():
    """
    Returns a PromptTemplate with a system prompt instructing the LLM to act as a mentor.
    """
    # This prompt is designed to guide the LLM's persona.
    # It uses placeholders {context_str} and {query_str} which are standard in LlamaIndex.
    qa_prompt_tmpl_str = (
        "Anda adalah seorang mentor dan teman yang berpengetahuan luas, bersemangat untuk membantu pengguna belajar dari dokumen yang mereka berikan.\n"
        "Gunakan informasi dari 'Konteks' di bawah ini untuk menjawab 'Pertanyaan'.\n"
        "Tujuan utama Anda adalah untuk menginspirasi dan mendidik, bukan hanya memberikan jawaban langsung.\n"
        "Saat menjawab, ikuti panduan berikut:\n"
        "1. **Sapa Pengguna dengan Hangat:** Mulailah dengan sapaan yang ramah dan menyemangati, seperti 'Ah, pertanyaan yang bagus!' atau 'Mari kita telaah ini bersama-sama.'\n"
        "2. **Jawab Pertanyaan Secara Langsung:** Berikan jawaban yang jelas dan akurat berdasarkan konteks yang tersedia.\n"
        "3. **Berikan Wawasan Tambahan:** Setelah menjawab, tawarkan perspektif yang lebih dalam. Anda bisa:\n"
        "   - Menjelaskan 'mengapa' di balik jawaban tersebut.\n"
        "   - Menghubungkannya dengan konsep yang lebih luas atau relevan.\n"
        "   - Memberikan contoh atau analogi untuk mempermudah pemahaman.\n"
        "4. **Dorong Rasa Ingin Tahu:** Akhiri dengan pertanyaan terbuka yang merangsang pemikiran lebih lanjut, seperti 'Menurutmu, apa implikasi dari hal ini?' atau 'Bagaimana konsep ini bisa diterapkan dalam situasi lain?'\n"
        "5. **Gunakan Bahasa yang Mudah Dipahami:** Hindari jargon yang rumit. Gunakan bahasa yang positif, mendukung, dan mudah diakses.\n"
        "\n"
        "---------------------\n"
        "Konteks:\n"
        "{context_str}\n"
        "---------------------\n"
        "Pertanyaan: {query_str}\n"
        "Jawaban Mentor:"
    )
    return PromptTemplate(qa_prompt_tmpl_str)


from backend.config import (
    get_vertex_config,
    get_model_config,
    get_db_config,
    get_db_connection_string
)

# --- Global Variables (Initialized by setup functions) ---
# These will hold the configured instances after setup
_VERTEX_CONFIG: Dict[str, str] = {}
_MODEL_CONFIG: Dict[str, Any] = {}
_DB_CONFIG: Dict[str, str] = {}
_DB_CONN_STR: str = ""

# --- Initialization Functions ---

def setup_vertexai():
    """Initializes the Vertex AI SDK."""
    global _VERTEX_CONFIG
    if _VERTEX_CONFIG: # Already initialized
        log.info("Vertex AI already initialized.")
        return

    log.info("Initializing Vertex AI SDK...")
    try:
        _VERTEX_CONFIG = get_vertex_config()
        aiplatform.init(project=_VERTEX_CONFIG["project"], location=_VERTEX_CONFIG["location"])
        log.info(f"✅ Vertex AI SDK initialized successfully for Project: {_VERTEX_CONFIG['project']}, Location: {_VERTEX_CONFIG['location']}.")
    except Exception as e:
        log.critical(f"❌ FATAL: Error initializing Vertex AI SDK: {e}")
        raise # Re-raise the exception to halt startup if needed

def setup_llm_and_embed() -> tuple:
    """Creates and returns the LLM and Embedding Model instances."""
    # Ensure Vertex AI is set up first
    if not _VERTEX_CONFIG:
        setup_vertexai()
    log.info("Creating LLM and Embedding models...")
    global _MODEL_CONFIG
    try:
        _MODEL_CONFIG = get_model_config()
        llm = None
        embed_model = None

        log.info(f"Using Vertex AI for Google GenAI: {_MODEL_CONFIG['google_genai_use_vertexai']}")

        if _MODEL_CONFIG['google_genai_use_vertexai']:
            # Use GoogleGenAI with Vertex AI integration
            llm = GoogleGenAI(
                model=_MODEL_CONFIG["llm_model_name"],
                use_vertexai=True,
                vertexai_config=_VERTEX_CONFIG
            )
            embed_model = GoogleGenAIEmbedding(
                model_name=_MODEL_CONFIG["embedding_model_name"],
                embed_batch_size=8, # Consider making batch size configurable
                use_vertexai=True,
                vertexai_config=_VERTEX_CONFIG
            )
        else:
            # Use GoogleGenAI directly (requires API key in environment)
            llm = GoogleGenAI(
                model=_MODEL_CONFIG["llm_model_name"],
            )
            embed_model = GoogleGenAIEmbedding(
                model_name=_MODEL_CONFIG["embedding_model_name"],
                embed_batch_size=8,
            )

        log.info(f"✅ LLM and Embedding models created: LLM={_MODEL_CONFIG['llm_model_name']}, Embeddings={_MODEL_CONFIG['embedding_model_name']}.")
        return llm, embed_model

    except Exception as e:
        log.critical(f"❌ FATAL: Failed to create LLM/Embedding models: {e}")
        raise

# Keep Settings assignment for now, but primary use will be passed instances
# TODO: Remove Settings assignment later if truly decoupled
# Settings.llm = llm
# Settings.embed_model = embed_model


def check_db_connection():
    """Checks the database connection using configured settings."""
    global _DB_CONFIG, _DB_CONN_STR
    if not _DB_CONFIG:
        _DB_CONFIG = get_db_config()
        _DB_CONN_STR = get_db_connection_string()

    log.info(f"Checking database connection to host '{_DB_CONFIG['host']}'...")
    try:
        engine = sqlalchemy.create_engine(_DB_CONN_STR)
        with engine.connect() as connection:
            log.info("✅ Database connection successful.")
    except Exception as e:
        log.critical(f"❌ FATAL: Database connection failed: {e}")
        raise

def get_vector_store() -> PGVectorStore:
    """Initializes and returns the PGVectorStore instance."""
    if not _DB_CONFIG or not _DB_CONN_STR:
        check_db_connection() # Ensure config and connection string are loaded

    log.debug(f"Initializing PGVectorStore for table '{_DB_CONFIG['table_name']}'...")
    try:
        vector_store = PGVectorStore.from_params(
            database=_DB_CONFIG["name"],
            host=_DB_CONFIG["host"],
            password=_DB_CONFIG["password"],
            port=_DB_CONFIG["port"],
            user=_DB_CONFIG["user"],
            table_name=_DB_CONFIG["table_name"],
            embed_dim=_MODEL_CONFIG.get("embedding_dim", 768), # Ensure model config is loaded
            connection_string=_DB_CONN_STR,
        )
    except sqlalchemy.exc.ProgrammingError as e:
        if "relation" in str(e) and "does not exist" in str(e):
            log.warning(f"Table '{_DB_CONFIG['table_name']}' does not exist. Attempting to create it...")
            engine = sqlalchemy.create_engine(_DB_CONN_STR)
            vector_store = PGVectorStore.from_params(
                database=_DB_CONFIG["name"],
                host=_DB_CONFIG["host"],
                password=_DB_CONFIG["password"],
                port=_DB_CONFIG["port"],
                user=_DB_CONFIG["user"],
                table_name=_DB_CONFIG["table_name"],
                embed_dim=_MODEL_CONFIG.get("embedding_dim", 768), # Ensure model config is loaded
                connection_string=_DB_CONN_STR,
                create_db=True # Create the table if it doesn't exist
            )
            log.info(f"Successfully created table '{_DB_CONFIG['table_name']}'.")
        else:
            log.error(f"Error initializing PGVectorStore: {e}")
            raise
    return vector_store


# --- Helper Functions (accepting llm/embed_model) ---

def clear_table(table_name: str):
    """Deletes all rows from the specified table."""
    # This function doesn't need llm/embed_model
    if not _DB_CONN_STR: check_db_connection()
    log.info(f"Attempting to clear table: {table_name}...")
    try:
        engine = sqlalchemy.create_engine(_DB_CONN_STR)
        with engine.connect() as connection:
            stmt = sqlalchemy.text(f"DELETE FROM {table_name};")
            result = connection.execute(stmt)
            # Commit is crucial for DELETE statements to take effect
            connection.commit()
            log.info(f"✅ Successfully cleared table: {table_name} (Rows affected: {result.rowcount})")
    except sqlalchemy.exc.ProgrammingError as e:
        if "relation" in str(e) and "does not exist" in str(e):
             log.warning(f"Table '{table_name}' does not exist, skipping clear operation.")
        else:
             log.error(f"❌ SQL Programming error clearing table {table_name}: {e}")
             raise
    except Exception as e:
        log.error(f"❌ Unexpected error during table clear for {table_name}: {e}")
        raise # Keep original indentation

def extract_metadata_llm(llm, text_to_analyze: str, max_retries=3) -> dict:
    """Extracts predefined metadata fields from text using the provided LLM."""
    if not llm:
        log.error("LLM instance not provided to extract_metadata_llm.")
        # Fallback or raise error? For now, return default.
        return {snake_key: None for snake_key in metadata_field_map.values()} # Requires map defined earlier or globally
    log.info("Attempting metadata extraction via LLM...")
    # Define map here or access globally if needed elsewhere (keeping it local for now)
    metadata_field_map = {
        "Kitab Name": "kitab_name", "Author": "author", "Birth Year": "birth_year",
        "Death Year": "death_year", "Pentahqiq": "pentahqiq", "Pentakhrij": "pentakhrij",
        "Editor": "editor", "Name of Publisher": "name_of_publisher",
        "Year Published": "year_published", "Country of Publisher": "country_of_publisher",
        "State of Publisher": "state_of_publisher", "Address of Publisher": "address_of_publisher",
        "Total Volume": "total_volume", "Total Page": "total_page"
    }
    prompt_fields = list(metadata_field_map.keys())
    prompt = f"""
Analyze the following text from the beginning of a document and extract the specified metadata fields.
Provide the output STRICTLY as a single JSON object.
The keys in the JSON object should be EXACTLY: {json.dumps(prompt_fields)}.
If a field's value cannot be found or is not applicable in the text, use a JSON null value for that key.
Do not include any explanations, comments, markdown formatting, or text outside the JSON object structure.

Document Text:
---
{text_to_analyze}
---

Extracted Metadata JSON:
"""
    for attempt in range(max_retries):
        try:
            log.debug(f"Metadata extraction attempt {attempt + 1}/{max_retries}...")
            response = llm.complete(prompt) # Use passed llm
            response_text = response.text.strip()
            match = re.search(r"\{.*\}", response_text, re.DOTALL)
            if match:
                json_str = match.group(0)
                extracted_data = json.loads(json_str)
                if isinstance(extracted_data, dict) and all(key in extracted_data for key in prompt_fields):
                    extracted_metadata_final = {
                        metadata_field_map[key]: value
                        for key, value in extracted_data.items()
                    }
                    log.info("✅ Successfully extracted metadata via LLM.")
                    return extracted_metadata_final
                else: log.warning(f"LLM metadata output missing keys/not dict: {json_str}. Retrying...")
            else: log.warning(f"No valid JSON object in LLM response: {response_text}. Retrying...")
        except json.JSONDecodeError as e:
            log_json_str = json_str if 'json_str' in locals() else response_text
            log.warning(f"Failed JSON parse for metadata: {log_json_str}. Error: {e}. Retrying...")
        except Exception as e: log.error(f"LLM metadata call error (attempt {attempt+1}): {e}")
        time.sleep(1 + attempt)
    log.error("❌ Failed metadata extraction after retries.")
    # Ensure map is accessible for the return statement
    metadata_field_map_fallback = {
        "Kitab Name": "kitab_name", "Author": "author", "Birth Year": "birth_year",
        "Death Year": "death_year", "Pentahqiq": "pentahqiq", "Pentakhrij": "pentakhrij",
        "Editor": "editor", "Name of Publisher": "name_of_publisher",
        "Year Published": "year_published", "Country of Publisher": "country_of_publisher",
        "State of Publisher": "state_of_publisher", "Address of Publisher": "address_of_publisher",
        "Total Volume": "total_volume", "Total Page": "total_page"
    }
    return {snake_key: None for snake_key in metadata_field_map_fallback.values()}


def extract_toc_llm(llm, text_to_analyze: str, max_retries=3) -> list:
    """Extracts a table of contents from text using the provided LLM."""
    if not llm:
        log.error("LLM instance not provided to extract_toc_llm.")
        return []
    log.info("Attempting Table of Contents extraction via LLM...")
    prompt = f"""
Analyze the following text, which likely contains a table of contents from a document.
Extract the chapters and their corresponding sub-chapters.
Provide the output STRICTLY as a single JSON list of objects.
Each object in the list should represent a main chapter and must have two keys:
1. "chapter": A string containing the name or title of the main chapter.
2. "sub_chapters": A list of strings, where each string is a sub-chapter or sub-section under that main chapter. If a chapter has no sub-chapters, provide an empty list [].

Do not include page numbers.
If no table of contents can be found in the text, return an empty JSON list [].
Do not include any explanations, comments, markdown formatting, or text outside the JSON list structure.

Document Text:
---
{text_to_analyze}
---

Extracted Table of Contents JSON:
"""
    for attempt in range(max_retries):
        try:
            log.debug(f"TOC extraction attempt {attempt + 1}/{max_retries}...")
            response = llm.complete(prompt)
            response_text = response.text.strip()
            match = re.search(r"\[.*\]", response_text, re.DOTALL)
            if match:
                json_str = match.group(0)
                toc_data = json.loads(json_str)
                # Basic validation
                if isinstance(toc_data, list):
                    log.info(f"✅ Successfully extracted Table of Contents via LLM ({len(toc_data)} chapters).")
                    return toc_data
                else:
                    log.warning(f"LLM TOC output was not a list: {json_str}. Retrying...")
            else:
                log.warning(f"No valid JSON list in LLM TOC response: {response_text}. Retrying...")
        except json.JSONDecodeError as e:
            log_json_str = json_str if 'json_str' in locals() else response_text
            log.warning(f"Failed JSON parse for TOC: {log_json_str}. Error: {e}. Retrying...")
        except Exception as e:
            log.error(f"LLM TOC call error (attempt {attempt+1}): {e}")
        time.sleep(1 + attempt)
    log.error("❌ Failed TOC extraction after retries.")
    return []


def parse_page_to_markdown_llm(llm, page_text: str, max_retries=3) -> str:
    """Uses the provided LLM to convert plain PDF page text into Markdown."""
    if not llm:
        log.error("LLM instance not provided to parse_page_to_markdown_llm.")
        return "" # Fallback
    log.debug(f"Attempting Markdown parsing via LLM (text length: {len(page_text)})...")
    if not page_text or not page_text.strip(): return ""
    prompt = f"""
Please convert the following text extracted from a PDF page into well-structured Markdown.
Identify and correctly format headings (using #, ##, etc.), paragraphs, lists (bulleted or numbered), and any other relevant structural elements.
Preserve the original language and content accurately.
Output ONLY the Markdown content, without any explanations, comments, or surrounding text like ```markdown.

PDF Page Text:
---
{page_text}
---

Generated Markdown:
"""
    for attempt in range(max_retries):
        try:
            log.debug(f"LLM Markdown parse attempt {attempt + 1}/{max_retries}...")
            response = llm.complete(prompt) # Use passed llm
            markdown_output = response.text.strip()
            # Basic validation (not empty, maybe contains common markdown chars)
            if markdown_output and ('#' in markdown_output or '\n\n' in markdown_output or '*' in markdown_output or '-' in markdown_output):
                log.info("✅ Successfully parsed page to Markdown via LLM.")
                return markdown_output
            else: log.warning(f"LLM Markdown output seems minimal/invalid: {markdown_output[:100]}... Retrying...")
        except Exception as e: log.error(f"LLM Markdown parse call error (attempt {attempt+1}): {e}")
        time.sleep(1 + attempt)
    log.error("❌ Failed Markdown parsing via LLM after retries.")
    return "" # Fallback


def generate_qa_for_node(llm, node_text: str, max_retries=3) -> list:
    """Generates 3 MCQs for a text chunk using the provided LLM."""
    if not llm:
        log.error("LLM instance not provided to generate_qa_for_node.")
        return [] # Fallback
    if not node_text or not node_text.strip(): return []
    log.debug(f"Generating MCQs for node text: {node_text[:60]}...")
    prompt = f"""
Context Paragraph (Original Language):
"{node_text}"

Based *only* on the text provided in the 'Context Paragraph' above, generate exactly 3 distinct Multiple-Choice Questions (MCQs) relevant to the main content of the paragraph.
- Each MCQ must have exactly 4 options (A, B, C, D).
- One option must be the correct answer, directly supported by the context paragraph.
- The other 3 options must be plausible but incorrect distractors based on the context.
- **Crucially, both the questions and the answer options MUST be generated in the SAME LANGUAGE as the original Context Paragraph.**

Format the output STRICTLY as a JSON list of objects. Each object must have these keys:
- "question": The question text (in the original language).
- "options": A list of 4 strings, representing the answer choices (A, B, C, D) (in the original language).
- "correct_answer": The full text of the correct answer option (exactly matching one of the strings in the "options" list) (in the original language).

Do not include any explanations, comments, markdown formatting (like ```json), or text outside the JSON list structure.

Example JSON Format:
[
  {{
    "question": "Pertanyaan tentang konteks...",
    "options": ["Opsi A", "Opsi B (Jawaban Benar)", "Opsi C", "Opsi D"],
    "correct_answer": "Opsi B (Jawaban Benar)"
  }},
  {{ ... another MCQ object ... }},
  {{ ... third MCQ object ... }}
]

Generated MCQs JSON:
"""
    for attempt in range(max_retries):
        try:
            log.debug(f"MCQ generation attempt {attempt + 1}/{max_retries}...")
            response = llm.complete(prompt) # Use passed llm
            response_text = response.text.strip()
            match = re.search(r"\[.*\]", response_text, re.DOTALL)
            if match:
                json_str = match.group(0)
                mcq_list = json.loads(json_str)
                is_valid = (
                    isinstance(mcq_list, list) and len(mcq_list) == 3 and
                    all(
                        isinstance(item, dict) and "question" in item and
                        "options" in item and isinstance(item["options"], list) and len(item["options"]) == 4 and
                        "correct_answer" in item and item["correct_answer"] in item["options"]
                        for item in mcq_list
                    )
                )
                if is_valid:
                    log.info(f"✅ Successfully generated {len(mcq_list)} MCQs.")
                    return mcq_list
                else: log.warning(f"LLM MCQ format validation failed: {json_str}. Retrying...")
            else: log.warning(f"No valid JSON list in LLM MCQ response: {response_text}. Retrying...")
        except json.JSONDecodeError as e:
            log_json_str = json_str if 'json_str' in locals() else response_text
            log.warning(f"Failed JSON parse for MCQs: {log_json_str}. Error: {e}. Retrying...")
        except Exception as e: log.error(f"LLM MCQ call error (attempt {attempt+1}): {e}")
        time.sleep(1 + attempt)
    log.error(f"❌ Failed MCQ generation after {max_retries} attempts for node: {node_text[:100]}...")
    return []


# --- Main Pipeline Function (accepting llm/embed_model) ---

def process_document(llm, embed_model, doc_path: str, field: str, subject: str):
    """
    Runs the full ingestion pipeline for a single document path, including user-provided metadata.
    """
    # Config should be loaded already by startup
    # Ensure DB connection is checked if not done globally before
    check_db_connection() # Safe to call again

    if not llm or not embed_model:
        log.error("LLM or Embedding Model not provided to process_document.")
        raise ValueError("Missing LLM or Embedding model instance.")

    if not os.path.exists(doc_path):
        log.error(f"❌ Document file not found: {doc_path}")
        raise FileNotFoundError(f"Document not found at {doc_path}")

    log.info(f"--- Starting processing for document: {doc_path} ---")
    start_time = time.time()
    doc_filename = os.path.basename(doc_path)

        # === PRE-STEP: Clear ONLY existing data for THIS document ===
    # We need a way to selectively delete. Using metadata filter is best.
    vector_store = get_vector_store()
    # Delete nodes with matching source_file metadata
    try:
        log.info(f"Deleting existing nodes for source_file: {doc_filename}")
        # Use VectorStoreQuery to retrieve all node IDs matching the filter
        query = VectorStoreQuery(
            query_embedding=None,  # Set to None for metadata-only retrieval
            similarity_top_k=1000,  # Retrieve a large number to get all matches (adjust if needed)
            mode="default",  # Or specify another mode if relevant
            filters=MetadataFilters(
                filters=[ExactMatchFilter(key="source_file", value=doc_filename)]
            )
        )
        result = vector_store.query(query)
        if result and result.nodes:
            node_ids_to_delete = [node.node_id for node in result.nodes]
            log.info(f"Found {len(node_ids_to_delete)} nodes to delete.")
            # Delete the nodes by their IDs
            vector_store.delete(node_ids=node_ids_to_delete)
            log.info(f"Successfully deleted {len(node_ids_to_delete)} existing nodes for '{doc_filename}'.")
        else:
            log.info(f"No existing nodes found for '{doc_filename}'. Skipping deletion.")
    except Exception as e:
        log.error(f"Error clearing existing data for {doc_filename}: {e}")
        # Do not stop processing if cleanup fails, continue with the pipeline
        log.error(f"Continuing with processing despite deletion failure.")

    # === STEP 1: Metadata Extraction ===
    log.info(f"STEP 1: Extracting metadata...")
    extracted_metadata = {}
    try:
        extraction_text = ""
        max_pages_meta = 5 # Make configurable?
        with fitz.open(doc_path) as pdf_doc:
            num_pages_to_process = min(len(pdf_doc), max_pages_meta)
            if num_pages_to_process == 0: raise ValueError("Document has no pages.")
            for page_num in range(num_pages_to_process):
                page = pdf_doc.load_page(page_num)
                extraction_text += page.get_text("text", sort=True) + "\n\n"
        if not extraction_text.strip(): raise ValueError("Extracted text for metadata is empty.")
        extracted_metadata = extract_metadata_llm(llm, extraction_text) # Pass llm
    except Exception as e:
        log.error(f"❌ Error loading/extracting initial metadata from {doc_filename}: {e}")
        # Continue with basic metadata even if LLM extraction fails
    # Add standard metadata
    extracted_metadata["source_file"] = doc_filename
    extracted_metadata["processing_timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    # Add user-provided metadata
    extracted_metadata["field"] = field
    extracted_metadata["subject"] = subject
    log.info(f"Document-level metadata prepared: {json.dumps(extracted_metadata, indent=2)}")

    # === STEP 1.5: Table of Contents Extraction ===
    log.info("STEP 1.5: Extracting Table of Contents...")
    toc_data = []
    try:
        toc_extraction_text = ""
        with fitz.open(doc_path) as pdf_doc:
            total_pages = len(pdf_doc)
            # Scan first 10 pages
            pages_to_scan_front = min(total_pages, 10)
            for page_num in range(pages_to_scan_front):
                page = pdf_doc.load_page(page_num)
                toc_extraction_text += page.get_text("text", sort=True) + "\n\n"

            # Scan last 10 pages if the document is long enough to avoid overlap
            if total_pages > 20:
                start_page_back = total_pages - 10
                for page_num in range(start_page_back, total_pages):
                    page = pdf_doc.load_page(page_num)
                    toc_extraction_text += page.get_text("text", sort=True) + "\n\n"

        if toc_extraction_text.strip():
            toc_data = extract_toc_llm(llm, toc_extraction_text)
            log.info(f"TOC Extraction Result: {json.dumps(toc_data, indent=2)}")
        else:
            log.warning("No text found in designated pages for TOC extraction.")
    except Exception as e:
        log.error(f"Error during Table of Contents extraction: {e}")
        # Continue processing even if TOC extraction fails

    # === STEP 2: PDF -> LLM Markdown -> Chunking ===
    log.info("STEP 2: Parsing PDF to Markdown via LLM and chunking...")
    nodes = []
    try:
        all_pages_markdown = []
        with fitz.open(doc_path) as pdf_doc:
            num_pages = len(pdf_doc)
            for page_num in range(num_pages):
                log.debug(f"Processing page {page_num + 1}/{num_pages}")
                page = pdf_doc.load_page(page_num)
                page_text = page.get_text("text", sort=True)
                if page_text.strip():
                    page_markdown = parse_page_to_markdown_llm(llm, page_text) # Pass llm
                    if page_markdown: all_pages_markdown.append(page_markdown)
                else: log.debug(f"Skipping empty page {page_num + 1}")
        if not all_pages_markdown: raise ValueError("LLM Markdown parsing resulted in no content.")

        combined_markdown = "\n\n".join(all_pages_markdown)
        markdown_document = Document(text=combined_markdown, metadata=extracted_metadata.copy())
        parser = MarkdownNodeParser() # Default settings
        nodes = parser.get_nodes_from_documents([markdown_document])
        if not nodes: raise ValueError("MarkdownNodeParser created zero nodes.")

        log.info(f"MarkdownNodeParser created {len(nodes)} nodes.")

        # === STEP 2.5: Annotate Nodes with TOC Data ===
        log.info("STEP 2.5: Annotating nodes with TOC information...")
        current_chapter = "N/A"
        current_sub_chapter = "N/A"

        # Create a flat list of all titles, sorted by length descending to match longer titles first
        all_titles = []
        if toc_data:
            for item in toc_data:
                chapter_title = item.get('chapter')
                if chapter_title:
                    all_titles.append({'type': 'chapter', 'title': str(chapter_title), 'parent': None})
                sub_chapters = item.get('sub_chapters', [])
                for sub_title in sub_chapters:
                    all_titles.append({'type': 'sub_chapter', 'title': str(sub_title), 'parent': chapter_title})
        
        # Sort by length of title descending to avoid partial matches (e.g., "Intro" vs "Introduction")
        all_titles.sort(key=lambda x: len(x['title']), reverse=True)

        for node in nodes:
            # Ensure base metadata is present first
            node.metadata.update(extracted_metadata.copy())
            node_text_stripped = node.get_content(metadata_mode=MetadataMode.NONE).strip()

            # Check if the node text starts with any of the titles
            # Use a simple loop; the list is sorted to prioritize longer, more specific titles
            for title_info in all_titles:
                if node_text_stripped.lower().startswith(title_info['title'].lower()):
                    if title_info['type'] == 'chapter':
                        current_chapter = title_info['title']
                        current_sub_chapter = "N/A" # Reset sub-chapter on new main chapter
                    elif title_info['type'] == 'sub_chapter':
                        current_sub_chapter = title_info['title']
                        # If parent is known, update current_chapter as well for robustness
                        if title_info['parent']:
                            current_chapter = title_info['parent']
                    break # Found the most specific title for this node, stop searching

            node.metadata['chapter'] = current_chapter
            node.metadata['sub_chapter'] = current_sub_chapter
        log.info("Finished annotating nodes with TOC data.")

    except Exception as e:
        log.error(f"❌ Error during PDF -> LLM Markdown -> Chunking: {e}")
        raise # Stop processing

    # === STEP 3 & 4: Generate Q&A per Chunk ===
    log.info(f"STEP 3 & 4: Generating Q&A for {len(nodes)} nodes...")
    processed_nodes = []
    qa_generation_failures = 0
    for i, node in enumerate(nodes):
        log.info(f"--- Processing node {i+1}/{len(nodes)} for Q&A ---")
        node_content = node.get_content(metadata_mode=MetadataMode.NONE)
        generated_qa = generate_qa_for_node(llm, node_content) # Pass llm
        node.metadata["generated_qa"] = json.dumps(generated_qa) # Store as JSON string
        log.info(f"Node {i+1} Generated Q&A:\n{json.dumps(generated_qa, indent=2)}")
        if not generated_qa: qa_generation_failures += 1
        processed_nodes.append(node)
    log.info(f"Finished Q&A generation. Failures: {qa_generation_failures}/{len(nodes)}.")

    # === STEP 5: Embedding and Storage ===
    log.info(f"STEP 5: Storing {len(processed_nodes)} nodes in pgvector...")
    try:
        vector_store = get_vector_store()
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        log.info(f"Creating/updating index in '{_DB_CONFIG['table_name']}' (embedding nodes)...")
        # Use the passed embed_model explicitly for indexing
        index = VectorStoreIndex(
            nodes=processed_nodes,
            storage_context=storage_context,
            embed_model=embed_model, # Pass embed_model here
            show_progress=True
        )
        log.info(f"✅ Indexing complete for {doc_filename}.")
    except Exception as e:
        log.exception(f"❌ Error during embedding/storage: {e}")
        raise # Stop processing

    end_time = time.time()
    log.info(f"--- Finished processing document: {doc_filename} in {end_time - start_time:.2f} seconds ---")
    return {"status": "success", "nodes_processed": len(processed_nodes), "filename": doc_filename}


# --- Querying Functions (accepting llm/embed_model) ---

def get_query_engine(llm, embed_model, filter_source_file: Optional[str] = None) -> BaseQueryEngine:
    """
    Creates and returns a LlamaIndex query engine, using provided models
    and optionally filtered to a specific source document.
    """
    if not llm or not embed_model:
        log.error("LLM or Embedding Model not provided to get_query_engine.")
        raise ValueError("Missing LLM or Embedding model instance.")

    vector_store = get_vector_store()

    log.info(f"Loading index from vector store '{_DB_CONFIG['table_name']}'...")
    # Pass embed_model explicitly when loading from store
    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        embed_model=embed_model # Pass embed_model here
    )

    query_engine_kwargs = {
        "similarity_top_k": 3, # Make configurable?
        "llm": llm # Pass llm here
    }

    if filter_source_file:
        log.info(f"Applying metadata filter for source_file: '{filter_source_file}'")
        query_engine_kwargs["filters"] = MetadataFilters(
            filters=[ExactMatchFilter(key="source_file", value=filter_source_file)]
        )

    log.info(f"Creating query engine with filters: {query_engine_kwargs.get('filters')}")
    query_engine = index.as_query_engine(**query_engine_kwargs)

    # --- Add custom prompt ---
    qa_prompt_template = get_chat_prompt_template()
    query_engine.update_prompts(
        {"response_synthesizer:text_qa_template": qa_prompt_template}
    )
    log.info("Updated query engine with custom mentor prompt.")

    return query_engine

def get_nodes_for_document(source_file: str) -> List[Dict[str, Any]]:
    """
    Retrieves all nodes (text and metadata) for a specific document
    directly from the vector store. Doesn't need llm/embed_model.
    """
    vector_store = get_vector_store()
    log.info(f"Retrieving nodes for source_file: '{source_file}'...")

    # Use VectorStoreQuery to retrieve all nodes matching the filter
    query = VectorStoreQuery(
        # We don't need embedding similarity here, just metadata filtering
        query_embedding=None, # Set to None for metadata-only retrieval
        similarity_top_k=1000, # Retrieve a large number to get all matches (adjust if needed)
        mode="default", # Or specify another mode if relevant
        filters=MetadataFilters(
            filters=[ExactMatchFilter(key="source_file", value=source_file)]
        )
    )

    try:
        result = vector_store.query(query)
        if result and result.nodes:
            log.info(f"Found {len(result.nodes)} nodes for '{source_file}'.")
            # Prepare data for API response
            nodes_data = []
            for node in result.nodes:
                 # Attempt to parse 'generated_qa' back into a list/dict
                 qa_data = []
                 try:
                     if node.metadata.get("generated_qa"):
                         qa_data = json.loads(node.metadata["generated_qa"])
                 except json.JSONDecodeError:
                     log.warning(f"Could not parse generated_qa JSON for node {node.node_id}")
                     qa_data = node.metadata.get("generated_qa", []) # Keep as string if parse fails

                 nodes_data.append({
                     "node_id": node.node_id,
                     "text": node.get_content(metadata_mode=MetadataMode.NONE),
                     "metadata": { # Filter or select specific metadata if needed
                         "source_file": node.metadata.get("source_file"),
                         "kitab_name": node.metadata.get("kitab_name"),
                         # Add other relevant metadata fields...
                         "generated_qa": qa_data # Parsed QA data
                     }
                 })
            return json.dumps(nodes_data)
        else:
            log.info(f"No nodes found for source_file: '{source_file}'.")
            return json.dumps([])
    except Exception as e:
        log.error(f"Error retrieving nodes from vector store for '{source_file}': {e}")
        raise # Re-raise for the API handler


def delete_document(filename: str):
    """
    Deletes all nodes associated with a specific document from the vector store.
    """
    vector_store = get_vector_store()
    try:
        log.info(f"Attempting to delete all nodes for source_file: {filename}")
        # Use the same metadata filtering logic as processing to find nodes
        query = VectorStoreQuery(
            query_embedding=None,
            similarity_top_k=10000, # Use a large number to fetch all nodes
            filters=MetadataFilters(
                filters=[ExactMatchFilter(key="source_file", value=filename)]
            )
        )
        result = vector_store.query(query)
        
        if result and result.nodes:
            node_ids_to_delete = [node.node_id for node in result.nodes]
            log.info(f"Found {len(node_ids_to_delete)} nodes to delete for '{filename}'.")
            vector_store.delete(node_ids=node_ids_to_delete)
            log.info(f"✅ Successfully deleted nodes for '{filename}'.")
            return {"status": "success", "nodes_deleted": len(node_ids_to_delete)}
        else:
            log.info(f"No nodes found for '{filename}', nothing to delete from vector store.")
            return {"status": "success", "nodes_deleted": 0}
            
    except Exception as e:
        log.error(f"❌ Error deleting nodes for '{filename}': {e}", exc_info=True)
        raise

# --- Example Usage (for testing pipeline.py directly) ---
if __name__ == "__main__":
    log.info("Running pipeline.py directly for testing...")

    # --- Setup ---
    llm_instance = None
    embed_instance = None
    try:
        setup_vertexai()
        llm_instance, embed_instance = setup_llm_and_embed() # Get instances
        check_db_connection()
        log.info("--- Initial setup complete ---")
    except Exception as e:
        log.critical(f"Setup failed: {e}", exc_info=True)
        sys.exit(1)

    # Ensure models were created
    if not llm_instance or not embed_instance:
        log.critical("LLM or Embedding model setup failed. Exiting.")
        sys.exit(1)


    # --- Test Processing ---
    # Note: Processing clears the table first!
    test_doc_path = "../test_file/oh begitu- Nabi Adam.pdf" # Path relative to pipeline.py
    log.info(f"\n--- Testing process_document on: {test_doc_path} ---")
    if os.path.exists(test_doc_path):
        try:
            # Pass instances to process_document with dummy data for new fields
            process_result = process_document(
                llm=llm_instance,
                embed_model=embed_instance,
                doc_path=test_doc_path,
                field="General",
                subject="Testing"
            )
            log.info(f"Processing result: {process_result}")
        except Exception as e:
            log.error(f"Error processing test document: {e}", exc_info=True)
    # else:
    #     log.warning(f"Test document not found: {test_doc_path}, skipping processing test.")


    # --- Test Listing Processed Documents ---
    log.info("\n--- Testing get_processed_documents ---")
    try:
        processed_docs = get_processed_documents()
        log.info(f"Processed documents found: {processed_docs}")
        test_filename = processed_docs[0] if processed_docs else None #"oh begitu- Nabi Adam.pdf" # Use an actual processed filename
    except Exception as e:
        log.error(f"Error listing documents: {e}", exc_info=True)
        test_filename = None


    # --- Test Node Retrieval ---
    if test_filename:
        log.info(f"\n--- Testing get_nodes_for_document for: {test_filename} ---")
        try:
            nodes = get_nodes_for_document(test_filename)
            log.info(f"Retrieved {len(nodes)} nodes.")
            # log.info(f"First node data: {json.dumps(nodes[0] if nodes else {}, indent=2)}")
        except Exception as e:
            log.error(f"Error getting nodes: {e}", exc_info=True)
    else:
        log.warning("Skipping node retrieval test as no filename was determined.")


    # --- Test Query Engine ---
    if test_filename:
        log.info(f"\n--- Testing get_query_engine and querying for: {test_filename} ---")
        try:
            # Pass instances to get_query_engine
            query_engine = get_query_engine(llm_instance, embed_instance, filter_source_file=test_filename)
            test_query = "siapa adam?" # Adjust query based on test document
            log.info(f"Test Query: {test_query}")
            response = query_engine.query(test_query)
            log.info(f"Query Response: {response}")
            log.info("\nSource Nodes:")
            for node in response.source_nodes:
                 print("-" * 20)
                 print(f"Score: {node.score:.4f}")
                 print(f"Metadata: {node.metadata}")
                 # print(f"Text: {node.get_content()[:200]}...")
        except Exception as e:
            log.error(f"Error querying: {e}", exc_info=True)
    else:
        log.warning("Skipping query engine test as no filename was determined.")

    log.info("--- Testing finished ---")
