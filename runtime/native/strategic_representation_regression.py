"""比较表示改动前后的核验结果；只在此回归中归一独立胜利计时差。"""
import argparse
import json
from pathlib import Path


def signature(scene):
    differences=[item for item in scene.get('differences',[]) if item['path']!='/win_time']
    status=scene['status']
    if status=='different' and not differences:
        status='equal'
    return {'status':status,'differences':differences,**({'reason':scene.get('reason')} if status=='error' else {})}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('old',type=Path)
    parser.add_argument('new',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    checked=0
    missing=[]
    changed=[]
    in_progress=[]
    for path in sorted(args.new.glob('source-*/audit.json')):
        if not (path.parent/'result.json').exists():
            in_progress.append(path.parent.name)
            continue
        old=args.old/path.parent.name/'audit.json'
        if not old.exists():
            missing.append(path.parent.name)
            continue
        old_rows={(row['type'],row['start'],row['end']):row for row in json.loads(old.read_text())}
        new_rows={(row['type'],row['start'],row['end']):row for row in json.loads(path.read_text())}
        for key in old_rows.keys()|new_rows.keys():
            if key not in old_rows or key not in new_rows:
                changed.append({'key':path.parent.name,'scene':key,'reason':'片段边界改变'})
            elif signature(old_rows[key])!=signature(new_rows[key]):
                changed.append({'key':path.parent.name,'scene':key,'old':signature(old_rows[key]),'new':signature(new_rows[key])})
            checked+=1
    result={'checked':checked,'in_progress_sources':in_progress,'missing_sources':missing,'changed':changed,'note':'此回归只判断表示改动是否新增资源/历史/随机状态或编译差异；正式终态核验仍将win_time保留为different'}
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'checked':checked,'missing':len(missing),'changed':len(changed)},ensure_ascii=False))


if __name__=='__main__':
    main()
