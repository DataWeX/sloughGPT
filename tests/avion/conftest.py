"""Make the arken package importable in tests without install."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "packages", "avion", "src"))
sys.path.insert(0, os.path.dirname(__file__))
