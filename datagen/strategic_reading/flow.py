"""独立的flow返回读取器；只用于核对正式YAML解码结果。"""
import json


def parts(text, delimiter=','):
    start = 0
    depth = 0
    quote = None
    escaped = False
    for i, char in enumerate(text):
        if quote:
            if char == quote and not escaped:
                quote = None
            escaped = char == '\\' and not escaped
        elif char in ('"', "'"):
            quote = char
        elif char in '{[':
            depth += 1
        elif char in '}]':
            depth -= 1
        elif char == delimiter and depth == 0:
            yield text[start:i].strip()
            start = i + 1
    yield text[start:].strip()


def read(text):
    text = text.strip()
    if text.startswith('{') and text.endswith('}'):
        result = {}
        for pair in parts(text[1:-1]):
            if not pair:
                continue
            key, sep, value = pair.partition(': ')
            if not sep:
                raise ValueError('flow字典缺少分隔符')
            result[read(key)] = read(value)
        return result
    if text.startswith('[') and text.endswith(']'):
        return [read(p) for p in parts(text[1:-1]) if p]
    if text.startswith('"'):
        return json.loads(text)
    if text.startswith("'") and text.endswith("'"):
        return text[1:-1].replace("''", "'")
    if text in {'true', 'false', 'null'}:
        return {'true': True, 'false': False, 'null': None}[text]
    try:
        return int(text)
    except ValueError:
        return text
