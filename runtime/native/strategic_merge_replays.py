"""按固定来源名单覆盖整局版本，不按相等结果筛选。"""
import argparse
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('patch',type=Path)
    parser.add_argument('keys',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    original=json.loads((args.base/'summary.json').read_text())
    updates=json.loads((args.patch/'summary.json').read_text())
    keys=set(json.loads(args.keys.read_text()))
    replacement={row['key']:row for row in updates}
    assert len(original)==150 and len({row['key'] for row in original})==150
    assert set(replacement)==keys
    assert all(row.get('status')!='error' for row in [*original,*updates])
    args.output.mkdir(parents=True,exist_ok=True)
    result=[]
    versions={}
    for row in original:
        key=row['key']
        root=args.patch if key in keys else args.base
        chosen=replacement[key] if key in keys else row
        assert (root/key/'viewer.json').exists()
        target=args.output/key
        if target.is_symlink():
            target.unlink()
        target.symlink_to(root/key,target_is_directory=True)
        result.append(chosen)
        versions[key]=str(root/key)
    (args.output/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    (args.output/'provenance.json').write_text(json.dumps({'base':str(args.base),'patch':str(args.patch),'fixed_keys_file':str(args.keys),'fixed_keys':sorted(keys),'selection':'所有固定名单来源整体替换，不按核验结果选择','versions':versions,'training_allowed':False},ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'games':len(result),'replaced':len(keys),'equal':sum(row['equal'] for row in result),'different':sum(row['different'] for row in result),'errors':sum(row['errors'] for row in result)},ensure_ascii=False))


if __name__=='__main__':
    main()
