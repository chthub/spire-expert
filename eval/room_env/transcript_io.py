"""JSONL按LF读取，不把模型文本中的Unicode段落分隔符当作换行。"""
import json
from pathlib import Path


def read_jsonl(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]
