"""全量公开名称检查分组并行，逐条核验逻辑复用revision7。"""
import contextlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from strategic_revision7_audit import check_source


def check_part(path):
    with (path/'progress.log').open('w') as log, contextlib.redirect_stdout(log):
        return check_source(path)


def check_source_parallel(source, jobs):
    parts = []
    count = min(12, len(jobs))
    for index in range(count):
        path = source.parent/'source-parts'/str(index)
        path.mkdir(parents=True, exist_ok=True)
        raw = path/'raw'
        if not raw.exists():
            raw.symlink_to(source/'raw', target_is_directory=True)
        (path/'source150-panel.json').write_text(json.dumps(jobs[index::count],ensure_ascii=False)+'\n')
        parts.append(path)
    counts = Counter()
    errors = []
    with ProcessPoolExecutor(max_workers=count) as pool:
        for result in pool.map(check_part, parts):
            counts.update(result['counts'])
            errors.extend(result['errors'])
    return {'counts':dict(counts),'errors':errors}
