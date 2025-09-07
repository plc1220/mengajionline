# -*- coding: utf-8 -*-
"""
Unit tests for the functions in the pipeline.py module.
"""

import json
import pytest
from unittest.mock import MagicMock

# Make sure the backend directory is in the python path for imports
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from pipeline import generate_qa_for_node

def test_generate_qa_for_node_success(mocker):
    """
    Tests the successful generation of Q&A from a text node.
    Mocks the LLM call to return a valid JSON response.
    """
    # --- Arrange ---
    # Mock the LLM instance and its `complete` method
    mock_llm = MagicMock()
    mock_response = MagicMock()
    
    # This is the simulated JSON output from the LLM
    expected_qa_list = [
        {
            "question": "What is the main topic?",
            "options": ["A", "B", "C", "D"],
            "correct_answer": "A"
        },
        {
            "question": "What is the second topic?",
            "options": ["E", "F", "G", "H"],
            "correct_answer": "F"
        },
        {
            "question": "What is the third topic?",
            "options": ["I", "J", "K", "L"],
            "correct_answer": "K"
        }
    ]
    # The LLM response text should be a JSON string within a code block
    mock_response.text = f"```json\n{json.dumps(expected_qa_list)}\n```"
    mock_llm.complete.return_value = mock_response

    node_text = "This is the sample text for the node to generate questions from."

    # --- Act ---
    result = generate_qa_for_node(mock_llm, node_text)

    # --- Assert ---
    # Ensure the LLM's complete method was called once
    mock_llm.complete.assert_called_once()
    
    # Ensure the result matches the expected list of dictionaries
    assert result == expected_qa_list
    assert len(result) == 3
    assert result[0]["question"] == "What is the main topic?"


def test_generate_qa_for_node_empty_input(mocker):
    """
    Tests that generate_qa_for_node returns an empty list for empty or whitespace-only input
    without calling the LLM.
    """
    # --- Arrange ---
    mock_llm = MagicMock()
    
    # --- Act ---
    result_empty = generate_qa_for_node(mock_llm, "")
    result_whitespace = generate_qa_for_node(mock_llm, "   \n\t ")

    # --- Assert ---
    # The LLM should not have been called
    mock_llm.complete.assert_not_called()
    
    # The result should be an empty list
    assert result_empty == []
    assert result_whitespace == []

def test_generate_qa_for_node_json_decode_error(mocker):
    """
    Tests the retry and failure logic when the LLM returns invalid JSON.
    """
    # --- Arrange ---
    mock_llm = MagicMock()
    mock_response = MagicMock()
    # Simulate a response that is not valid JSON
    mock_response.text = "This is not JSON."
    mock_llm.complete.return_value = mock_response

    node_text = "Some valid node text."
    
    # --- Act ---
    result = generate_qa_for_node(mock_llm, node_text, max_retries=2) # Lower retries for faster test

    # --- Assert ---
    # The LLM should have been called `max_retries` times
    assert mock_llm.complete.call_count == 2
    
    # The final result should be an empty list, indicating failure
    assert result == []