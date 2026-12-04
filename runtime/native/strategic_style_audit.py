"""核对实际页面和交付样例无旧层级、空列表、数字键引号及常驻弃药。"""
import argparse
import json
import re
from pathlib import Path

PATTERNS={'旧决策层级':r'当前决策更新:','空列表':r': \[\]','数字键引号':r'^\s+[\'\"]\d+(?::[^\'\"]*)?[\'\"]:','冗余实体字段':r'(?:名称|稀有度|效果说明):','常驻弃药选项':r'^\s+- \d+: 弃[^\n:：，,]*药水\s*$'}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('viewer',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    items=[]
    for path in sorted(args.root.glob('source-*/viewer.json')):
        items.append((path,json.loads(path.read_text())))
    for path in sorted(args.viewer.glob('*.json')):
        value=json.loads(path.read_text())
        viewers=[value] if 'rooms' in value else [v for group in value['categories'].values() for v in group]+value['events']
        items.extend((path,v) for v in viewers)
    errors=[]
    checked=0
    for path,viewer in items:
        for ri,room in enumerate(viewer['rooms']):
            for ti,turn in enumerate(room['turns']):
                if turn['role']!='user':
                    continue
                checked+=1
                for kind,pattern in PATTERNS.items():
                    if match:=re.search(pattern,turn['text'],re.MULTILINE):
                        errors.append({'file':str(path),'key':viewer['meta']['key'],'room_index':ri,'turn_index':ti,'kind':kind,'match':match[0]})
    report={'user_pages_checked':checked,'checks':list(PATTERNS),'errors':errors}
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'checked':checked,'errors':len(errors)},ensure_ascii=False))
    raise SystemExit(bool(errors))


if __name__=='__main__':
    main()
