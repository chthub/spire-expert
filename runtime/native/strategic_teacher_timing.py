"""负责人批准的计时口径：保留原证据，仅忽略根字段win_time。"""
import json


def normalize_game(private):
    path=private/'audit.json'
    if not path.exists():return
    audits=json.loads(path.read_text())
    original=private/'audit-before-timing-policy.json'
    if not original.exists():original.write_text(json.dumps(audits,ensure_ascii=False)+'\n')
    changed={}
    timing=[]
    for scene in audits:
        raw=scene.get('differences',[])
        clocks=[item for item in raw if item['path']=='/win_time']
        if not clocks:continue
        remaining=[item for item in raw if item['path']!='/win_time']
        timing.append({'type':scene['type'],'start':scene['start'],'end':scene['end'],'only_timing_different':not remaining,'differences':clocks})
        scene.update(differences=remaining)
        if scene['status']=='different' and not remaining:scene['status']='equal'
        changed[scene['type'],scene['start'],scene['end']]=scene['status']
    if not timing:return
    (private/'timing-policy-audit.json').write_text(json.dumps(timing,ensure_ascii=False)+'\n')
    path.write_text(json.dumps(audits,ensure_ascii=False)+'\n')
    viewer=json.loads((private/'viewer.json').read_text())
    for room in viewer['rooms']:
        for scene in room['validation']:
            key=scene['type'],scene.get('start'),scene.get('end')
            if key in changed:scene['status']=changed[key]
            if scene.get('verified_with_rewards'):
                start,end=scene['verified_with_rewards']
                if ('REWARDS',start,end) in changed:scene['status']=changed['REWARDS',start,end]
        room['usable']=bool(room['validation']) and all(scene['status']=='equal' for scene in room['validation'])
    (private/'viewer.json').write_text(json.dumps(viewer,ensure_ascii=False)+'\n')
    production_path=private/'production-result.json'
    if production_path.exists():
        production=json.loads(production_path.read_text())
        terminal=production['terminal']
        for name,status in [('equal','equal'),('different','different'),('errors','error')]:terminal[name]=sum(scene['status']==status for scene in audits)
        if 'final_differences' in terminal:
            terminal['final_differences']=[row for row in terminal['final_differences'] if row['path']!='/win_time']
            terminal['final_equal_after_resync']=not terminal['final_differences']
        production['timing_only_segments']=sum(row['only_timing_different'] for row in timing)
        production_path.write_text(json.dumps(production,ensure_ascii=False)+'\n')
