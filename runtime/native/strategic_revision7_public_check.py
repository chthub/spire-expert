"""全量实际对话与五份公开文件的边界、内部标记和user逆解析核对。"""

from release_config import path as release_path
import json
from collections import Counter
from pathlib import Path

from sim.compact_view import format_compact_text, parse_compact_text
from sim.strategic_presentation import minimal_arguments
from sim.strategic_tools import REGISTRY, conforms
from strategic_json_host import W
from strategic_revision7_audit import MARKERS
from strategic_tool_public_audit import inspect, reject_constant

ROOTS = [release_path('STRATEGIC_REVISION7_PUBLIC_CHECK_LOCAL_LOCAL_STRATEGIC_REVISION7_FULL150', 'local/local-strategic-revision7-full150'), release_path('STRATEGIC_REVISION7_PUBLIC_CHECK_LOCAL_LOCAL_STRATEGIC_REVISION7_NEW40_V4', 'local/local-strategic-revision7-new40-v4'), release_path('STRATEGIC_REVISION7_PUBLIC_CHECK_LOCAL_LOCAL_STRATEGIC_REVISION7_EXTRA', 'local/local-strategic-revision7-extra')]
OUT = W / 'out/strategic-pages/revision7'


def viewers(blob):
    if 'rooms' in blob:
        return [blob]
    return [value for group in blob['categories'].values() for value in group] + blob['events']


def main():
    counts = Counter()
    errors = []
    paths = [path for root in ROOTS for path in sorted(root.glob('*/viewer.json'))] + sorted((OUT / 'viewer').glob('*.json'))
    for path in paths:
        blob = json.loads(path.read_text(), parse_constant=reject_constant)
        inspect(blob, str(path), errors)
        for viewer in viewers(blob):
            for room in viewer['rooms']:
                for turn in room['turns']:
                    counts['turns'] += 1
                    assert turn['role'] in {'user', 'assistant', 'tool', 'auto'}
                    for marker in MARKERS:
                        if marker in turn['text']:
                            errors.append({'file': str(path), 'marker': marker})
                    if turn['role'] == 'user':
                        parsed = parse_compact_text(turn['text'])
                        assert parse_compact_text(format_compact_text(parsed)) == parsed
                        counts['reversible_user_pages'] += 1
                    if turn['role'] == 'assistant':
                        call = json.loads(turn['text'])
                        name, args = call['name'], call['arguments']
                        assert conforms(args, REGISTRY[name]['function']['parameters'])
                        assert minimal_arguments(name, args) == args
                        counts['valid_minimal_calls'] += 1
    result = {'files': len(paths), 'counts': dict(counts), 'errors': errors}
    (OUT / 'public-final.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    assert not errors
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
