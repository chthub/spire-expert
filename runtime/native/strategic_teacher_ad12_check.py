"""AD12房间级硬性检查、原因排行与全量阈值。"""
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.append('local/python')
from strategic_revision7_audit import check_runs
from strategic_teacher_check import DATA, ROOT, write
from strategic_teacher_parallel_check import check_source_parallel
from strategic_teacher_probability_checks import check as probability_check
from strategic_teacher_room_checks import category, ranking, terminal_categories
from strategic_teacher_timing import normalize_game
from strategic_token_report import measure, summarize, tokenizer


def main():
    jobs=json.loads(Path(sys.argv[1]).read_text())
    scope=sys.argv[2] if len(sys.argv)>2 else 'ad12'
    assert scope in {'ad12','ad12-smoke','ad12-stop'}
    planned_games=8250 if scope=='ad12-stop' else len(jobs)
    stage=ROOT/'checks'/scope
    source=stage/'source'
    execution=stage/'execution'
    source.mkdir(parents=True,exist_ok=True)
    (source/'raw').mkdir(exist_ok=True)
    execution.mkdir(parents=True,exist_ok=True)
    for job in jobs:
        key=job['key']
        normalize_game(DATA/'diagnostics'/key)
        for path,target in [(source/'raw'/key,DATA/'native'/key),(execution/key,DATA/'diagnostics'/key)]:
            if not path.exists():path.symlink_to(target,target_is_directory=True)
        native_result=json.loads((DATA/'native'/key/'result.json').read_text())
        assert native_result.get('complete') or native_result.get('trajectory_complete'),key
    write(source/'source150-panel.json',jobs)
    names=check_source_parallel(source,jobs)
    references=check_runs(execution)
    write(stage/'names.json',names)
    write(stage/'references.json',references)
    source_errors=defaultdict(list)
    for error in names['errors']:source_errors[error['game']].append(error)
    reference_errors=defaultdict(list)
    for error in references['errors']:
        key=error.get('key') or Path(error['file']).parent.name
        reference_errors[key].append(error)
    import strategic_revision7_native_attributes as attributes
    attributes.BASES=[source]
    attributes.OUT=stage/'native-attributes.json'
    try:attributes.main()
    except AssertionError:pass
    native_attrs=json.loads(attributes.OUT.read_text())
    for error in native_attrs['errors']:
        key=error.get('game',error.get('key'))
        assert key is not None,error
        source_errors[key].append(error)
    tokens=measure(execution,tokenizer(),pattern='*/viewer.json')
    write(stage/'tokens.json',tokens)
    token_rows={(row['key'],row['room_index']):row for row in tokens['details']}
    eligible=stage/'eligible'
    eligible.mkdir(exist_ok=True)
    viewers=[]
    cells=defaultdict(lambda:{'games':0,'wins':0,'unknown_outcomes':0,'floors':[],'rooms':0,'usable_rooms':0,'tokens':[],'interfaces':defaultdict(int),'low_probability':defaultdict(lambda:{'examples':0,'below_0.5':0})})
    source_error_rooms=defaultdict(dict)
    for job in jobs:
        key=job['key']
        if source_errors[key]:
            needed=defaultdict(set)
            for error in source_errors[key]:
                reason=error.get('error','原生属性同名冲突')
                needed[error['step']].add(category(reason) if 'NativePageError' in reason else '牌面名称或原生属性检查失败')
            with gzip.open(DATA/'native'/key/'decisions.jsonl.gz','rt') as stream:
                for line in stream:
                    row=json.loads(line)
                    if row['step'] in needed:
                        run=row['state']['run']
                        source_error_rooms[key].setdefault((run['act']+1,run['floor']-1),set()).update(needed[row['step']])
        viewer=json.loads((execution/key/'viewer.json').read_text())
        native_result=json.loads((DATA/'native'/key/'result.json').read_text())
        result=json.loads((execution/key/'production-result.json').read_text())
        cell=cells[f"{job['character']}/A{job['ascension']}"]
        cell['games']+=1
        cell['wins']+=result['win'] is True
        cell['unknown_outcomes']+=result['win'] is None
        cell['floors'].append(result['final_floor'])
        errors_by_room=defaultdict(list)
        for error in reference_errors[key]:
            if 'room_index' in error:errors_by_room[error['room_index']].append(error)
            else:
                for i,room in enumerate(viewer['rooms']):
                    if room['floor']==error['floor']:errors_by_room[i].append(error)
        examples=json.loads((execution/key/'demonstrations.json').read_text())
        teacher=json.loads((execution/key/'teacher-actions.json').read_text())
        by_turn={(row['room_index'],row['turn_index']):row for row in examples}
        audit_path=execution/key/'audit.json'
        audits={(row.get('start'),row.get('end')):row for row in json.loads(audit_path.read_text())} if audit_path.exists() else {}
        for index,room in enumerate(viewer['rooms']):
            reasons=terminal_categories(room,audits)
            if not native_result['complete']:reasons.append('原生卡住:重复动作不推进，6000动作上限')
            for error in errors_by_room[index]:
                reasons.append('内部标记残留' if 'marker' in error else '引用不可解析:'+error.get('kind','未知引用'))
            reasons.extend(source_error_rooms[key].get((room['act'],room['floor']),[]))
            length=token_rows[key,index]
            if length['tokens']>4096:reasons.append('正文超过4096 token')
            if any(t.get('page_type')=='MINIGAME' and '水晶球' in t['text'] for t in room['turns']):reasons.append('水晶球选格')
            for ti,turn in enumerate(room['turns']):
                if turn['role']=='assistant':
                    example=by_turn.get((index,ti))
                    reasons.extend(probability_check(turn,example,teacher))
            reasons=sorted(set(reasons))
            room.update(training_usable=not reasons,unusable_reasons=reasons,unusable_reason_categories=reasons,tokens=length['tokens'],reference_template_tokens=length['template_tokens'])
            room['checks']={'references':not any('marker' not in error for error in errors_by_room[index]),'no_internal_markers':not any('marker' in error for error in errors_by_room[index]),'unique_names_and_native_attributes':(room['act'],room['floor']) not in source_error_rooms[key]}
            cell['rooms']+=1
            cell['usable_rooms']+=not reasons
            cell['tokens'].append(length['tokens'])
            interface='未知'
            for ti,turn in enumerate(room['turns']):
                if turn['role']=='user':
                    interface=turn.get('page_type','未知')
                    cell['interfaces'][interface]+=1
                elif turn['role']=='assistant' and (index,ti) in by_turn:
                    by_turn[index,ti].update(category=interface,training_usable=not reasons)
                    cell['low_probability'][interface]['examples']+=1
                    cell['low_probability'][interface]['below_0.5']+=by_turn[index,ti]['probability_product']<.5
        target=DATA/'runs'/job['character']/f"A{job['ascension']:02}"/job['seed']
        for example in examples:example['training_usable']=viewer['rooms'][example['room_index']]['training_usable']
        write(target/'dialogue.json',viewer)
        write(target/'demonstrations.json',examples)
        result.update(status='checked',all_rooms_checked=True,training_usable_rooms=sum(room['training_usable'] for room in viewer['rooms']),total_rooms=len(viewer['rooms']),training_ready=any(room['training_usable'] for room in viewer['rooms']))
        write(target/'result.json',result)
        public_battles=[]
        for line in (DATA/'native'/key/'battles.jsonl').read_text().splitlines():
            record=json.loads(line)
            public_battles.append({field:value for field,value in record.items() if field in {'kind','index','character','act','floor','room','encounter','hp','max_hp','rounds','won','timed_out'}})
        write(target/'battles.json',public_battles)
        viewers.append((key,viewer))
        write(eligible/key/'viewer.json',{**viewer,'rooms':[room for room in viewer['rooms'] if room['training_usable']]})
    for cell in cells.values():
        cell['floor_distribution']=summarize(cell['floors'])
        cell['token_distribution']=summarize(cell['tokens'])
    summary=ranking(viewers)
    summary['cells']=cells
    summary['usable_room_checks']={name:{'passed':sum(room['checks'][name] for _,viewer in viewers for room in viewer['rooms'] if room['training_usable']),'total':summary['usable_rooms']} for name in ('references','no_internal_markers','unique_names_and_native_attributes')}
    assert all(row['passed']==row['total'] for row in summary['usable_room_checks'].values())
    eligible_refs=check_runs(eligible)
    assert not eligible_refs['errors'],eligible_refs['errors']
    assert all(not source_errors[key] or all(not room['training_usable'] for room in viewer['rooms'] if (room['act'],room['floor']) in source_error_rooms[key]) for key,viewer in viewers)
    summary.update(games=len(jobs),eligible_references=eligible_refs,source_counts=names['counts'],thresholds_exceeded=[])
    summary['threshold_denominator_games']=planned_games
    known={row['category'] for row in json.loads((DATA/'reports/ad12-stop/summary.json').read_text())['ranking']}
    known.update({'原生卡住:重复动作不推进，6000动作上限','水晶球选格','严格终态差异:win_time'})
    summary['known_reason_categories']=sorted(known)
    summary['potential_new_reason_categories']=[row for row in summary['ranking'] if row['category'] not in known]
    summary['gate_policy']='已报告类别不触发停批；未确认的新类别继续编译并最终单列'
    confirmed_path=DATA/'reports/ad13/confirmed-new-categories.json'
    confirmed=set(json.loads(confirmed_path.read_text()))-known if confirmed_path.exists() else set()
    summary['confirmed_new_reason_categories']=sorted(confirmed)
    for row in summary['ranking']:
        if row['category'] in confirmed and row['games']>.01*planned_games:summary['thresholds_exceeded'].append(f"新确认类别{row['category']}影响{row['games']}/{planned_games}局，超过1%")
    new_unusable=sum(any(reason in confirmed for reason in room['unusable_reason_categories']) for _,viewer in viewers for room in viewer['rooms'])
    if confirmed and new_unusable>.02*summary['rooms']:summary['thresholds_exceeded'].append(f'新确认类别不可用房间{new_unusable}/{summary["rooms"]}超过2%')
    summary['only_timing_different_comparisons']=0
    for job in jobs:
        for name in ['timing-audit.json','timing-policy-audit.json']:
            path=DATA/'diagnostics'/job['key']/name
            if path.exists():summary['only_timing_different_comparisons']+=sum(bool(row['only_timing_different']) for row in json.loads(path.read_text()))
    summary['mapping_candidates']=[row for row in summary['ranking'] if row['games']>=10]
    write(DATA/'reports'/scope/'summary.json',summary)
    for name in ['names.json','references.json','native-attributes.json','tokens.json']:write(DATA/'reports'/scope/name,json.loads((stage/name).read_text()))
    lines=['| 类别 | 涉及房间数 | 涉及对局数 | 实例 |','|---|---:|---:|---|']
    for row in summary['ranking']:lines.append(f"| {row['category']} | {row['rooms']} | {row['games']} | {row['example']['key']} / 房间{row['example']['room_index']} |")
    (DATA/'reports'/scope/'不可用原因排行.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(summary,ensure_ascii=False),flush=True)
    if summary['thresholds_exceeded']:raise SystemExit(2)


if __name__=='__main__':main()
