"""已有正常先古开局的连续原生动作前缀，仅补独立牌包工具样例。"""
from __future__ import annotations

from release_config import path as release_path

import argparse
import gzip
import json
from pathlib import Path

from strategic_json_host import W


def main():
    old=W/'out/strategic-pages/revision3/raw'
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=release_path('STRATEGIC_EXTRA_PREFIX_LOCAL_LOCAL_STRATEGIC_EXTRA_PREFIX_V1', 'local/local-strategic-extra-prefix-v1'))
    output=parser.parse_args().output
    (output/'raw').mkdir(parents=True,exist_ok=True)
    jobs=[]
    for key in ('sample-extra-REGENT-A0-PB71DAJEMW','sample-extra-SILENT-A10-89RZK444Q7'):
        source=old/key
        result=json.loads((source/'result.json').read_text())
        with gzip.open(source/'decisions.jsonl.gz','rt') as stream:
            records=[json.loads(line) for line in stream]
        end=next(row['step'] for row in records if row['decision']=='MAP')
        prefix=[row for row in records if row['step']<end]
        if [row['step'] for row in prefix]!=list(range(end)):
            raise ValueError('先古前缀包含未记录的战斗动作，不能重建原过程')
        replay=output/(key+'.jsonl.gz')
        with gzip.open(replay,'wt') as stream:
            stream.write(json.dumps({'win':result['win']})+'\n')
            for row in prefix:
                stream.write(json.dumps({'a':row['action']})+'\n')
        target=output/'raw'/key
        if not target.exists():
            target.symlink_to(source,target_is_directory=True)
        jobs.append({'key':key,'character':result['character'],'seed':result['seed'],'ascension':result['ascension'],'replay':str(replay),'sample_scope':'validated_ancient_prefix','prefix_end':end})
    (output/'source150-panel.json').write_text(json.dumps(jobs,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'base':str(output),'jobs':jobs},ensure_ascii=False))


if __name__=='__main__':
    main()
