"""从全部已编译审计快速定位未映射界面；不替代全量三检查。"""

from release_config import path as release_path
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from strategic_teacher_room_checks import category

DATA=release_path('STRATEGIC_TEACHER_MAPPING_INVENTORY_LOCAL_STRATEGIC_TEACHER_V1', 'local/strategic_teacher_v1')


def scan(job):
    path=DATA/'diagnostics'/job['key']/'audit.json'
    rows=json.loads(path.read_text())
    found=[]
    for row in rows:
        if row.get('status')=='error':
            reason=str(row.get('reason',row.get('error','未知')))
            label=category(reason)
            if any(word in label for word in ['未映射','未对应']):found.append({'category':label,'key':job['key'],'start':row.get('start'),'end':row.get('end'),'reason':reason})
    return found


def main():
    jobs=json.loads((DATA/'jobs.json').read_text());groups=defaultdict(list)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for rows in pool.map(scan,jobs):
            for row in rows:groups[row['category']].append(row)
    result=[]
    for label,rows in groups.items():
        keys=sorted({row['key'] for row in rows})
        result.append({'category':label,'games':len(keys),'keys':keys,'examples':rows[:5]})
    result.sort(key=lambda row:(-row['games'],row['category']))
    target=DATA/'reports/ad13/unmapped-initial.json';target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps({'compiled_games_scanned':len(jobs),'categories':result},ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
