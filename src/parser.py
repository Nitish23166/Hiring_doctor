# src/parser.py

import json

def load_candidates(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)