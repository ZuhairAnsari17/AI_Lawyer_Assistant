"""
Quick-start entry point for the FastAPI application.
Usage: python api_server.py
"""

import sys
import os
from pathlib import Path

# Ensure src/ is on the path (needed when running directly, not via pip install -e .)
_here = Path(__file__).resolve().parent
if str(_here / "src") not in sys.path:
    sys.path.insert(0, str(_here / "src"))

from AI_Lawyer.api.main import main

if __name__ == "__main__":
    main()
