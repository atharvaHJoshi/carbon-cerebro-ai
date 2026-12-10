"""Export the FastAPI app's OpenAPI document to static files in docs/.

Usage: venv/bin/python scripts/export_openapi.py
"""

import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.main import app

spec = app.openapi()

json_path = "docs/openapi.json"
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(spec, f, indent=2, sort_keys=False)
    f.write("\n")

yaml_path = "docs/openapi.yaml"
with open(yaml_path, "w", encoding="utf-8") as f:
    yaml.safe_dump(spec, f, sort_keys=False, allow_unicode=True)

print(f"wrote {json_path} ({len(json.dumps(spec))} bytes)")
print(f"wrote {yaml_path}")