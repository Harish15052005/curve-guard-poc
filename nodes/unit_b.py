"""
Curve Guard — Unit B Independent Scenario-Blind Edge Node Process.

Binds local P2P UDP 127.0.0.1:5002 <-> Peer Unit A 127.0.0.1:5001.
Reads raw frames from Cam B feed, runs YOLOv8n + tripwire speed/exit tracking.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from nodes.edge_node import run_node_cli


if __name__ == "__main__":
    run_node_cli("unit_b")
