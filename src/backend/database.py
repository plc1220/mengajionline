# -*- coding: utf-8 -*-
"""
Database models and session management for the application.
"""

import logging
from sqlalchemy import create_engine, Column, Integer, String, DateTime, Text
from sqlalchemy.orm import sessionmaker, declarative_base
from sqlalchemy.sql import func
from backend.config import get_db_connection_string

log = logging.getLogger(__name__)

# --- Database Setup ---
try:
    DB_CONN_STR = get_db_connection_string()
    engine = create_engine(DB_CONN_STR)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base = declarative_base()
    log.info("Database engine and session created successfully.")
except Exception as e:
    log.critical(f"❌ FATAL: Could not create database engine or session: {e}")
    # Exit or handle gracefully if the DB is essential for startup
    raise

# --- SQLAlchemy Models ---

class DocumentStatus(Base):
    """
    SQLAlchemy model for tracking the status of processed documents.
    """
    __tablename__ = "document_status"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String, unique=True, index=True, nullable=False)
    status = Column(String, nullable=False, default="uploaded") # uploaded, processing, completed, error
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    def __repr__(self):
        return f"<DocumentStatus(filename='{self.filename}', status='{self.status}')>"


def init_db():
    """
    Initializes the database and creates tables if they don't exist.
    """
    log.info("Initializing database and creating tables if they don't exist...")
    try:
        Base.metadata.create_all(bind=engine)
        log.info("✅ Database tables checked/created successfully.")
    except Exception as e:
        log.error(f"❌ Error creating database tables: {e}")
        raise

# --- Dependency for FastAPI ---

def get_db():
    """
    FastAPI dependency to get a DB session.
    Ensures the session is always closed after the request.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()