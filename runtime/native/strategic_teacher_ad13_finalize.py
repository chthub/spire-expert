"""全8250局完成、未映射类处理后发布按房间可用的版本。"""
import json
import time
from collections import Counter, defaultdict

from strategic_reference_audit import audit
from strategic_teacher_check import DATA, ROOT, write
from strategic_teacher_finalize import NAMES, OUT
from strategic_tool_delivery import CATEGORIES, room_categories


def main():
    report=json.loads((DATA/'reports/ad12/summary.json').read_text())
    jobs=json.loads((DATA/'jobs.json').read_text())
    assert len(jobs)==report['games']==8250
    assert not report['thresholds_exceeded'],report['thresholds_exceeded']
    assert len(report['cells'])==55 and all(cell['games']==150 for cell in report['cells'].values())
    assert all(row['passed']==row['total']==report['usable_rooms'] for row in report['usable_room_checks'].values())
    unresolved=[row for row in report['ranking'] if row['games']>=10 and any(word in row['category'] for word in ['未映射','NativePageError','未对应'])]
    assert not unresolved,unresolved
    totals=defaultdict(Counter)
    chosen={};categories=defaultdict(list);events={};timing_games=0;timing_comparisons=0
    index_path=DATA/'training-rooms.jsonl.tmp'
    with index_path.open('w') as index:
        for job in jobs:
            path=DATA/'runs'/job['character']/f"A{job['ascension']:02}"/job['seed']/'dialogue.json'
            viewer=json.loads(path.read_text());assert viewer['meta']['complete'],job['key']
            timing_count=0
            for sidecar in ['timing-audit.json','timing-policy-audit.json']:
                timing_path=DATA/'diagnostics'/job['key']/sidecar
                if timing_path.exists():timing_count+=sum(bool(row['only_timing_different']) for row in json.loads(timing_path.read_text()))
            timing_games+=timing_count>0;timing_comparisons+=timing_count
            counts=totals[job['character']];counts['games']+=1;counts['wins']+=viewer['meta']['outcome']=='win';counts['unknown']+=viewer['meta']['outcome']=='unknown'
            if viewer['meta']['outcome']=='unknown':assert not any(room['training_usable'] for room in viewer['rooms']),job
            if job['ascension']==10 and job['character'] not in chosen and viewer['meta']['outcome']=='win':chosen[job['character']]=viewer
            for ri,room in enumerate(viewer['rooms']):
                counts['rooms']+=1;counts['usable_rooms']+=room['training_usable']
                if not room['training_usable']:continue
                assert all(room['checks'].values())
                index.write(json.dumps({'key':job['key'],'dialogue':str(path.relative_to(DATA)),'room_index':ri,'training_usable':True},ensure_ascii=False)+'\n')
                kinds,titles=room_categories(room)
                if any('献祭本次卡牌奖励' in turn['text'] for turn in room['turns'] if turn['role']=='user'):kinds.add('SACRIFICE_REWARD')
                entry={'meta':viewer['meta'],'rooms':[room]}
                for kind in kinds:
                    if len(categories[kind])<3:categories[kind].append(entry)
                for title in titles:
                    if len(events)<10:events.setdefault(title,{'name':title,**entry})
    index_path.replace(DATA/'training-rooms.jsonl')
    assert set(chosen)==set(NAMES) and all(row['games']==1650 for row in totals.values())
    assert sum(row['unknown'] for row in totals.values())==2
    assert timing_comparisons==report['only_timing_different_comparisons']
    write(DATA/'reports/ad13/timing-summary.json',{'games_with_timing_only_differences':timing_games,'total_games':8250,'timing_only_comparisons':timing_comparisons,'policy':'仅忽略根/win_time，其他非计时字段严格','evidence':'diagnostics/<key>/timing-audit.json及timing-policy-audit.json'})
    viewer_dir=OUT/'viewer';viewer_dir.mkdir(parents=True,exist_ok=True)
    for role,viewer in chosen.items():write(viewer_dir/(role+'.json'),viewer)
    samples={'categories':{kind:categories[kind] for kind in sorted(set(CATEGORIES)|set(categories))},'events':list(events.values())}
    write(viewer_dir/'samples.json',samples)
    assert len(list(viewer_dir.glob('*.json')))==6
    refs=Counter()
    for value in [*chosen.values(),*[entry for entries in samples['categories'].values() for entry in entries],*samples['events']]:
        counts,errors=audit(value,'revision8-final');assert not errors,errors;refs.update(counts)
    start=int((ROOT/'ad13-start.epoch').read_text());end=int((ROOT/'ad13-compile-end.epoch').read_text())
    throughput={'compile_workers':11,'native_workers':7,'xver_workers':4,'max_task_processes':58,'cpu_only':True,'reused_compilations':541,'new_compilations':7709,'elapsed_seconds':end-start,'new_games_per_hour':7709*3600/(end-start),'scope':'AD13续编，不含此前541局用时；包含本次运行的I/O与等待'}
    write(DATA/'reports/ad13/throughput.json',throughput)
    write(OUT/'delivery-audit.json',{'files':sorted(path.name for path in viewer_dir.glob('*.json')),'references':dict(refs),'roles':totals,'sample_counts':{kind:len(entries) for kind,entries in samples['categories'].items()}})
    lines=['# strategic_teacher_v1（revision8）','','包含五角色、A0–10每格150局的8250局原生及已编译检查对话；训练仅纳入training_usable=true房间。水晶球、超长或其它核验失败房间及2局卡住对局不入训。','',f"可用房间 {report['usable_rooms']}/{report['rooms']}（{100*report['usable_rooms']/report['rooms']:.2f}%）。三项检查在可用房间各{report['usable_rooms']}/{report['usable_rooms']}通过。",'','| 角色 | 胜／已知终局 | 未知／全部局 | 可用／全部房间 |','|---|---:|---:|---:|']
    for role,name in NAMES.items():
        row=totals[role];lines.append(f"| {name} | {row['wins']}/{row['games']-row['unknown']} | {row['unknown']}/{row['games']} | {row['usable_rooms']}/{row['rooms']} |")
    lines.extend(['','## 已检查范围与训练入口','','- 8250局对话全部编译与检查；200小批包含在内，55格各150。','- training-rooms.jsonl仅列可训练房间；runs内每个房间及assistant/auto示范均有training_usable。读取时必须按房间标记过滤。','- 原生胜负未知2局均为重复动作不推进状态，6000条动作齐全，可重放；整局不可用，win=null，未记为败。诊断见reports/ad13/unknown-native-runs.json。',f"- 可用房间引用{report['eligible_references']['references']['resolved']}/{report['eligible_references']['references']['references']}解析。完整名称、引擎属性和内部标记检查见reports/ad12。",f"- 根字段win_time不参与局面等价，仅计时不同影响{timing_games}/8250局，比较{timing_comparisons}次单列，timing-audit.json或timing-policy-audit.json保留原差异。其它局面字段继续严核。",'- 水晶球仍整房不入训；已报告类别不触发停批，待确认新类在summary单列。','- 不可用原因排行及实例：reports/ad12/不可用原因排行.md；已接入类别：reports/ad13/mappings.json。','', '## 实际吞吐','',f"续编7709局耗时{end-start}秒，实际{throughput['new_games_per_hour']:.2f}局/小时；native7+xver4 worker，任务进程上限58，CPU运行。此前541局复用不计入此吞吐分子。",'', '## 目录','','- native/：原生轨迹、战斗、检查点和终局诊断；完整存档/RNG不进入模型。','- diagnostics/：编译、原生动作p/value重评估、逐片段终态与计时审计。','- runs/：user/assistant/tool/auto对话、房间可用标记、示范及公开战斗摘要；本轮不定system。','- reports/ad12/：全量检查、55格胜负/终层/token/界面/低概率统计、原因排行。','- reports/ad13/：原生卡住诊断、接入类别及实际吞吐。',f'- 五角色完整局及samples.json：{viewer_dir}。','','查看工具支持牌组、遗物、药水、本幕地图；查询不推进。多利之镜单张复制使用既有选择工具和可选牌面行。页面与工具格式沿用已批准规范。'])
    (DATA/'README.md').write_text('\n'.join(lines)+'\n')
    (OUT/'README.md').write_text('\n'.join(lines)+'\n')
    (OUT.parents[2]/'STRATEGIC_PAGES.md').write_text('\n'.join(lines)+'\n')
    status={'native_collected':8250,'compiled_and_checked':8250,'room_usable':report['usable_rooms'],'rooms':report['rooms'],'three_checks':report['usable_room_checks'],'five_viewers_and_samples':True,'unmapped_at_least_10_games_remaining':[],'finished_at_epoch':time.time(),'training_ready':False,'complete':False}
    write(OUT/'completion-audit.json',status)
    print(json.dumps(status,ensure_ascii=False),flush=True)
    # 最终训练就绪由质量/归档读回核对后单独原子开启。


if __name__=='__main__':main()
