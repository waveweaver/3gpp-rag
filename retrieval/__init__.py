"""Retrieval components and an evaluation harness for the 3GPP RAG system.

Kept separate from ingest.py/query.py (which serve the interactive Ollama app) so retrieval
quality can be measured without Ollama or ChromaDB running.
"""
