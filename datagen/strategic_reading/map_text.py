"""独立解析正式完整地图文本，只用于复核图结构，不提供主答案。"""
import re
from itertools import pairwise

from sim.mapfmt import KINDS

ROOM = re.compile(r'(首领|先古|战|精|火|店|宝|\?)\((\d+),(\d+)\)')
REVERSE = {name: kind for kind, name in KINDS.items()}


def decode(lines):
    rooms = {}
    edges = set()
    definitions = {}
    expressions = []

    def tokens(text):
        output = []
        i = 0
        while i < len(text):
            match = ROOM.match(text, i)
            if match:
                p = (int(match[2]), int(match[3]))
                rooms[p] = REVERSE[match[1]]
                output.append(('room', p))
                i = match.end()
            elif text[i].isalpha() and text[i].isascii():
                j = i + 1
                while j < len(text) and text[j].isalpha() and text[j].isascii():
                    j += 1
                output.append(('ref', text[i:j]))
                i = j
            elif text[i] in '()[]/→':
                output.append(text[i])
                i += 1
            elif text[i].isspace():
                i += 1
            else:
                raise ValueError('地图语法不识别：' + text[i:])
        return output

    def parse(text):
        stream = tokens(text)
        index = 0

        def atom():
            nonlocal index
            t = stream[index]
            index += 1
            if t in ('(', '['):
                result = series()
                expected = ')' if t == '(' else ']'
                if stream[index] != expected:
                    raise ValueError('地图括号不匹配')
                index += 1
                return result
            if isinstance(t, tuple):
                return t
            raise ValueError('地图缺少节点')

        def choice():
            nonlocal index
            result = [atom()]
            while index < len(stream) and stream[index] == '/':
                index += 1
                result.append(atom())
            return ('choice', result) if len(result) > 1 else result[0]

        def series():
            nonlocal index
            result = [choice()]
            while index < len(stream) and stream[index] == '→':
                index += 1
                result.append(choice())
            return ('series', result) if len(result) > 1 else result[0]
        result = series()
        if index != len(stream):
            raise ValueError('地图有未消费的字符')
        return result

    for text in lines:
        if '：' in text:
            name, text = text.split('：', 1)
            expr = parse(text)
            definitions[name] = expr
        else:
            expr = parse(text)
        expressions.append(expr)

    def visit(expr, chain=()):
        kind, value = expr
        if kind == 'room':
            return {value}, {value}
        if kind == 'ref':
            if value in chain:
                raise ValueError('地图循环引用')
            starts, _ = visit(definitions[value], (*chain, value))
            return starts, starts
        parts = [visit(item, chain) for item in value]
        if kind == 'choice':
            return set().union(*(p[0] for p in parts)), set().union(*(p[1] for p in parts))
        for left, right in pairwise(parts):
            edges.update((a, b) for a in left[1] for b in right[0])
        return parts[0][0], parts[-1][1]
    for expression in expressions:
        visit(expression)
    return rooms, edges
