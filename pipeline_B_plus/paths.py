"""Folder locations shared by the Pipeline B+ scripts.

The Ridge part of B+ reuses the session-level sentence embeddings that Pipeline B already
computed (pipeline_B/data_cache), so both folders must sit next to each other.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIPELINE_B = HERE.parent / "pipeline_B"
FEATURE_CACHE = PIPELINE_B / "data_cache"

if str(PIPELINE_B) not in sys.path:
    sys.path.insert(0, str(PIPELINE_B))
