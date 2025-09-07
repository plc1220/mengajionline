import os
from dotenv import load_dotenv

# Load .env file from the root directory
dotenv_path = os.path.join(os.path.dirname(__file__), '..', '..', '.env')
load_dotenv(dotenv_path=dotenv_path, override=True)

def get_vertex_config() -> dict:
    """Retrieves Vertex AI configuration from environment variables."""
    project = os.getenv("GOOGLE_CLOUD_PROJECT")
    location = os.getenv("GOOGLE_CLOUD_LOCATION")
    if not project or not location:
        raise ValueError("Missing Vertex AI configuration (Project or Location).")
    return {"project": project, "location": location}

def get_model_config() -> dict:
    """Retrieves Model configuration from environment variables."""
    return {
        "llm_model_name": os.getenv("LLM_VERSION", "gemini-2.5-flash-001"),
        "embedding_model_name": os.getenv("EMBEDDING_MODEL_NAME", "text-embedding-004"),
        "embedding_dim": int(os.getenv("EMBEDDING_DIM", 768)),
        "google_genai_use_vertexai": os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "false").lower() == "true"
    }

def get_db_config() -> dict:
    """Retrieves Database configuration from environment variables."""
    config = {
        "name": os.getenv("DB_NAME", "your_db_name"),
        "host": os.getenv("DB_HOST", "localhost"),
        "password": os.getenv("DB_PASSWORD", "your_db_password"),
        "port": os.getenv("DB_PORT", "5432"),
        "user": os.getenv("DB_USER", "your_db_user"),
        "table_name": os.getenv("DB_TABLE_NAME", "kitab_search_gemini_flash_final")
    }
    if not all(config.values()):
        raise ValueError("Missing Database configuration.")
    return config

def get_db_connection_string() -> str:
    """Constructs the full database connection string."""
    db_config = get_db_config()
    return f"postgresql://{db_config['user']}:{db_config['password']}@{db_config['host']}:{db_config['port']}/{db_config['name']}"