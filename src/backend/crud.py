# -*- coding: utf-8 -*-
"""
CRUD (Create, Read, Update, Delete) operations for the database models.
"""

import logging
from sqlalchemy.orm import Session
from typing import List, Optional

import database

log = logging.getLogger(__name__)


def get_document_status(db: Session, filename: str) -> Optional[database.DocumentStatus]:
    """Retrieves a document's status from the database."""
    return db.query(database.DocumentStatus).filter(database.DocumentStatus.filename == filename).first()

def get_all_document_statuses(db: Session) -> List[database.DocumentStatus]:
    """Retrieves all document statuses from the database."""
    return db.query(database.DocumentStatus).all()

def create_or_update_document_status(
    db: Session,
    filename: str,
    status: str,
    error_message: Optional[str] = None
) -> database.DocumentStatus:
    """Creates a new document status record or updates an existing one."""
    db_doc = get_document_status(db, filename)
    if db_doc:
        log.info(f"Updating status for '{filename}' to '{status}'")
        db_doc.status = status
        db_doc.error_message = error_message
    else:
        log.info(f"Creating new status record for '{filename}' with status '{status}'")
        db_doc = database.DocumentStatus(
            filename=filename,
            status=status,
            error_message=error_message
        )
        db.add(db_doc)
    db.commit()
    db.refresh(db_doc)
    return db_doc

def delete_document_status(db: Session, filename: str):
    """Deletes a document's status record from the database."""
    db_doc = get_document_status(db, filename)
    if db_doc:
        log.info(f"Deleting status record for '{filename}'")
        db.delete(db_doc)
        db.commit()
        return {"message": "deleted"}
    return None