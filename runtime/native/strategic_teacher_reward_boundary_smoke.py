"""复用原生轨迹，独立目录验证奖励页后的待选边界；不覆盖生产。"""

from release_config import path as release_path
import json
from pathlib import Path

import strategic_teacher_worker as worker

ROOT=release_path('STRATEGIC_TEACHER_REWARD_BOUNDARY_SMOKE_LOCAL_LOCAL_STRATEGIC_AD13_REMAP_SMOKE', 'local/local-strategic-ad13-remap-smoke')
DATA=release_path('STRATEGIC_TEACHER_REWARD_BOUNDARY_SMOKE_LOCAL_STRATEGIC_TEACHER_V1', 'local/strategic_teacher_v1')


def main():
    worker.ROOT=ROOT/'work';worker.DATA=ROOT/'data'
    worker.DATA.mkdir(parents=True,exist_ok=True)
    native=worker.DATA/'native'
    if not native.exists():native.symlink_to(DATA/'native',target_is_directory=True)
    worker.initialize()
    job=next(job for job in json.loads((DATA/'jobs.json').read_text()) if job['key']=='train-DEFECT-A00-R800_100080')
    worker.run(job)
    audits=json.loads((worker.DATA/'diagnostics'/job['key']/'audit.json').read_text())
    row=next(row for row in audits if row['start']==648 and row['type']=='REWARDS')
    assert row['status']=='equal',row
    assert row['stopped_at_source_pending_selection'],row
    following=[row for row in audits if row.get('start')==659]
    assert following and all(row['status']=='equal' for row in following),following
    assert not any(row['status']=='error' and '待选择缺少原过程' in row.get('reason','') for row in audits)
    print('真实原生648–659奖励边界与659后续移除选择均严格相等',flush=True)


if __name__=='__main__':main()
