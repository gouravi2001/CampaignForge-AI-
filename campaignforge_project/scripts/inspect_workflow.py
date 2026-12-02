"""Print node IDs, class types and input names from a ComfyUI API workflow JSON."""
from __future__ import annotations
import json
import sys
from pathlib import Path

if len(sys.argv) != 2:
    raise SystemExit("Usage: python scripts/inspect_workflow.py path/to/workflow_api.json")
path = Path(sys.argv[1])
workflow = json.loads(path.read_text(encoding="utf-8"))
for node_id, node in workflow.items():
    inputs = node.get("inputs", {}) if isinstance(node, dict) else {}
    print(f"Node {node_id}: {node.get('class_type', '?')}")
    for input_name, value in inputs.items():
        print(f"  - {input_name}: {value!r}")
