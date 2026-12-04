"""读取最终证据逐项验收；不把批次退出码当逐局成功。"""

from release_config import path as release_path
import json
import subprocess
from pathlib import Path

W=release_path('STRATEGIC_REVISION5_COMPLETION_LOCAL_ALPHADEFECT', 'local/alphadefect')
S=W.parent/'native-strategy'
L=W/'out/strategic-pages/revision5'
F=release_path('STRATEGIC_REVISION5_COMPLETION_LOCAL_LOCAL_STRATEGIC_REVISION5_DELIVERY150', 'local/local-strategic-revision5-delivery150')


def load(path):
    return json.loads(path.read_text())


def main():
    delivery=load(L/'validation/delivery-audit.json')
    tokens=load(L/'token-final.json')['revision5']
    maps=load(L/'map-token-final.json')
    parity=load(L/'parity-final/parity30-summary.json')
    mid=load(release_path('STRATEGIC_REVISION5_COMPLETION_LOCAL_AUDIT_JSON', 'local/audit.json'))
    equal_mid=[row for row in mid if row['status']=='equal']
    public=load(L/'public-audit-final.json')
    wire=load(L/'wire-audit-final.json')
    regression=load(L/'representation-regression-final.json')
    summary=load(F/'summary.json')
    checks={
        'executed_150':len(summary)==150 and all(row.get('status')!='error' for row in summary),
        'finished_150':delivery['finished_games']==150 and not delivery['partial_games'],
        'all_rooms_measured':tokens['games']==150 and tokens['rooms']==delivery['room_counts']['all'],
        'independent_openings_30':parity['count']==parity['same_scene']==parity['text_equal']==30,
        'comparable_mid_at_least150':len(equal_mid)>=150 and all(row['status'] in {'equal','unimportable'} for row in mid),
        'samples_17_each3':len(delivery['sample_counts'])==17 and all(n==3 for n in delivery['sample_counts'].values()),
        'events_10':delivery['distinct_sample_events']==10,
        'nonroute_median_le700':tokens['by_type']['非选路房间']['median']<=700,
        'nonroute_p90_le1500':tokens['by_type']['非选路房间']['p90']<=1500,
        'first_map_round_le3000':not tokens['first_map_over3000'],
        'first_map_and_all_candidates_le3000':not maps['over3000'] and maps['summary']['n']==425,
        'mid_includes_rewards':any(row['category']=='REWARDS' for row in equal_mid),
        'all_rooms_le4000':not tokens['over4000'],
        'full_map_once_per_act':not tokens['repeated_act_maps'],
        'public_boundary_and_format':not public['errors'] and public['executed_run_files']==150 and public['viewer_files']==3,
        'all_user_text_roundtrip':not wire['errors'] and wire['checked']>=8052,
        'no_gameplay_regression':not regression['changed'] and not regression['missing_sources'] and regression['checked']==14160,
        'quality':load(L/'quality-v4.json')['exit_code']==0,
        'viewer_only3':len(list((L/'viewer').iterdir()))==3,
        'documents_current':'revision5' in (W/'STRATEGIC_PAGES.md').read_text() and '下一决定统一' in (S/'log/局外工具清单.md').read_text(),
    }
    meta_equal={}
    for key in ('source-DEFECT-NXRL8TYB3Z','source-SILENT-VW9W4MSPL9'):
        old=load(W/f'out/strategic-pages/revision4/viewer/{key}.json')
        new=load(L/f'viewer/{key}.json')
        meta_equal[key]=old['meta']==new['meta']
    checks['requested_meta_unchanged']=all(meta_equal.values())
    checksum=subprocess.run(['sha256sum','-c','SHA256SUMS'],cwd=L,capture_output=True,text=True,check=False)
    (L/'checksum-check.log').write_text(checksum.stdout+checksum.stderr)
    checks['checksums_verified']=checksum.returncode==0
    result={'revision':5,'complete':all(checks.values()),'checks':checks,'requested_meta_equal':meta_equal,'additional_measurements':{'first_map_whole_room_over3000':len(tokens['first_map_room_over3000']),'whole_room_template_over4096':sum(row['template_tokens']>4096 for row in tokens['details']),'whole_room_template_max':max(row['template_tokens'] for row in tokens['details']),'scope':'首次选路目标按完整地图与全部候选合计；整个先古房另含先古选择与选牌等多轮，单独报告。模板额外含system/schema，不以正文替代训练长度。'},'strict_state_comparison':{'ignored':['start_time','run_time','save_time'],'win_time_still_compared':True},'training_started':False,'remaining':[key for key,value in checks.items() if not value]}
    (L/'completion-audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    raise SystemExit(not result['complete'])


if __name__=='__main__':
    main()
