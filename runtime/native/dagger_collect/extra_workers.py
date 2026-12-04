"""只增加七个工作进程；从队尾取局，单局锁防止与原调度重叠。"""
from release_config import path as release_path
import concurrent.futures
import json
import time
from runtime.native.dagger_collect import batch

def main():
    from runtime.native.dagger_collect import interim
    interim.main()
    tasks = []
    for i, job in reversed(list(enumerate(batch.jobs()))):
        folder = batch.BASE / 'runs' / job['key']
        if (folder / 'result.json').exists():
            continue
        process = folder / 'process.json'
        if process.exists():
            from pathlib import Path
            pid = json.loads(process.read_text())['pid']
            command = Path(f'/proc/{pid}/cmdline')
            if command.exists() and job['key'].encode() in command.read_bytes():
                continue
        tasks.append((i, job))
    records = []
    start = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=7) as pool:
        iterator = iter(tasks)
        pending = {pool.submit(batch.run, next(iterator)) for _ in range(min(7, len(tasks)))}
        while pending:
            done, pending = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                record = future.result()
                records.append(record)
                batch.write(batch.BASE / 'extra-progress.json', {'records': records, 'seconds': time.time() - start})
                print(json.dumps(record), flush=True)
                if record.get('exit', 0):
                    failure = batch.BASE / 'runs' / record['key'] / 'failure.json'
                    category = json.loads(failure.read_text()).get('error', '执行异常') if failure.exists() else '执行异常'
                    record['failure_category'] = category
                    known_path = batch.BASE / 'known-failures.json'
                    known = set(json.loads(known_path.read_text())) if known_path.exists() else set()
                    same = sum((r.get('failure_category') == category for r in records))
                    completed = len(list((batch.BASE / 'runs').glob('*/result.json')))
                    if category not in known and same / max(1, completed) > 0.02:
                        batch.write(batch.BASE / 'extra-paused.json', record)
                        return
                task = next(iterator, None)
                if task:
                    pending.add(pool.submit(batch.run, task))
    batch.write(batch.BASE / 'extra-complete.json', {'records': records, 'seconds': time.time() - start})
if __name__ == '__main__':
    main()
