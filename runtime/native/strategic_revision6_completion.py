"""revision6交付逐项核验；引用分母覆盖真实全部来源与公开样例。"""

from release_config import path as release_path
import json
import subprocess
from pathlib import Path

W=release_path('STRATEGIC_REVISION6_COMPLETION_LOCAL_ALPHADEFECT', 'local/alphadefect')
S=W.parent/'native-strategy'
L=W/'out/strategic-pages/revision6'
F=release_path('STRATEGIC_REVISION6_COMPLETION_LOCAL_LOCAL_STRATEGIC_REVISION6_V3_FULL150', 'local/local-strategic-revision6-v3-full150')


def load(path):
    return json.loads(path.read_text())


def main():
    summary=load(F/'summary.json')
    delivery=load(L/'validation/delivery-audit.json')
    references=load(L/'reference-final.json')
    tokens=load(L/'token-final.json')['revision6']
    opening=load(L/'parity-v3/parity30-summary.json')
    mid=load(release_path('STRATEGIC_REVISION6_COMPLETION_LOCAL_AUDIT_JSON', 'local/audit.json'))
    equal=[row for row in mid if row['status']=='equal']
    public=load(L/'public-final.json')
    wire=load(L/'wire-final.json')
    checks={
        'all150_executed':len(summary)==150 and all(row.get('status')!='error' for row in summary),
        'all150_complete':delivery['finished_games']==150 and not delivery['partial_games'],
        'all150_refs_resolve':references['groups']['all_runs']['files']==150 and references['groups']['all_runs']['references']>0 and references['groups']['all_runs']['references']==references['groups']['all_runs']['resolved'],
        'public_refs_resolve':references['groups']['delivery']['files']==3 and references['groups']['delivery']['references']>0 and references['groups']['delivery']['references']==references['groups']['delivery']['resolved'],
        'no_reference_errors':not references['errors'],
        'public_page_style':not load(L/'style-final.json')['errors'],
        'openings30_equal':opening['count']==opening['same_scene']==opening['text_equal']==30,
        'mid_at_least150_equal':len(equal)>=150 and all(row['status'] in {'equal','unimportable'} for row in mid),
        'mid_includes_rewards':any(row['category']=='REWARDS' for row in equal),
        'categories17_each3':len(delivery['sample_counts'])==17 and all(n==3 for n in delivery['sample_counts'].values()),
        'events10':delivery['distinct_sample_events']==10,
        'all_rooms_tokenized':tokens['games']==150 and tokens['rooms']==delivery['room_counts']['all'],
        'json_text_roundtrip':not wire['errors'] and wire['checked']>=references['groups']['all_runs']['calls'],
        'public_boundary_and_format':not public['errors'] and public['executed_run_files']==150 and public['viewer_files']==3,
        'only_three_public_files':len(list((L/'viewer').iterdir()))==3,
        'quality':load(L/'quality-v4.json')['exit_code']==0,
        'documents_current':'revision6' in (W/'STRATEGIC_PAGES.md').read_text() and '牌面名' in (S/'log/局外工具清单.md').read_text(),
    }
    meta={}
    for key in ('source-DEFECT-NXRL8TYB3Z','source-SILENT-VW9W4MSPL9'):
        meta[key]=load(L/f'viewer/{key}.json')['meta']==load(W/f'out/strategic-pages/revision5/viewer/{key}.json')['meta']
    checks['requested_meta_unchanged']=all(meta.values())
    checksum=subprocess.run(['sha256sum','-c','SHA256SUMS'],cwd=L,capture_output=True,text=True,check=False)
    (L/'checksum-check.log').write_text(checksum.stdout+checksum.stderr)
    checks['checksum_verified']=checksum.returncode==0
    report={'revision':6,'complete':all(checks.values()),'checks':checks,'references':references['groups'],'requested_meta_equal':meta,'strict_state_ignored_fields':['start_time','run_time','save_time'],'win_time_still_compared':True,'training_started':False,'remaining':[key for key,value in checks.items() if not value]}
    (L/'completion-audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    raise SystemExit(not report['complete'])


if __name__=='__main__':
    main()
