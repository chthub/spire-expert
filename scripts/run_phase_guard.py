"""持久记录阶段失败和有效进度；监护判断不向运行中的任务发信号。"""

import json
import time

from scripts.local_weight_cache import atomic_json


class PhaseGuard:
    def __init__(self, journal, alert, revision, now=time.time, idle=1800):
        self.journal = journal
        self.alert = alert
        self.revision = revision
        self.now = now
        self.idle = idle
        self.db = json.loads(journal.read_bytes()) if journal.is_file() else {'revisions': {}}
        self.records = self.db['revisions'].setdefault(revision, {})

    def save(self):
        atomic_json(self.journal, self.db, durable_directory=True)

    def begin(self, phase):
        if phase not in self.records:
            self.records[phase] = {'last_progress': self.now(), 'progress': {}, 'failures': {}, 'block': None}
            self.save()
        return self.records[phase]

    def enter(self, phase):
        record = self.begin(phase)
        if record['block'] is None:
            record['last_progress'] = self.now()
            self.save()

    def block(self, phase, record, cause):
        if record['block'] is None:
            alert = {'revision': self.revision, 'phase': phase, 'cause': cause, 'at_epoch': self.now(),
                     'last_progress_epoch': record['last_progress'], 'failures': len(record['failures']),
                     'progress': record['progress'], 'action': '保留活动进程；退出后阻止同条件重启'}
            record['block'] = alert
            self.save()
            atomic_json(self.alert, alert, durable_directory=True)
        return record['block']

    def observe(self, phase, progress):
        record = self.begin(phase)
        if any(n > record['progress'].get(k, 0) for k, n in progress.items()):
            for key, value in progress.items():
                record['progress'][key] = max(value, record['progress'].get(key, 0))
            record['last_progress'] = self.now()
            self.save()
        if self.now() - record['last_progress'] >= self.idle:
            return self.block(phase, record, 'effective_progress_stalled')
        return record['block']

    def failure(self, phase, attempt, detail):
        record = self.begin(phase)
        if attempt not in record['failures']:
            record['failures'][attempt] = {'at_epoch': self.now(), 'detail': detail}
            self.save()
        if len(record['failures']) >= 2:
            return self.block(phase, record, 'repeated_stage_failure')
        return record['block']

    def blocker(self, phase):
        return self.records.get(phase, {}).get('block')
