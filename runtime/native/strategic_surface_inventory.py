"""从只读来源生成奖励来源索引，仅输出官方名称、机制说明和文件行号。"""

from release_config import path as release_path
from collections import defaultdict
import json
from pathlib import Path
import re
import subprocess
import sys

W = Path(__file__).resolve().parents[1]
S = W.parent / "native-strategy"
sys.path.insert(0,str(S))
from sim.descriptions import Descriptions

SOURCE = release_path('STRATEGIC_SURFACE_INVENTORY_LOCAL_SOURCE', 'local/source')


def main():
    terms=json.loads((S/'gamedb/v0.111.0/terms.json').read_text())['terms']
    index={(item['category'],item['id'].replace('_','').lower()):item for item in terms}
    refs=defaultdict(list)
    pattern=r'new (GoldReward|PotionReward|RelicReward|CardReward|SpecialCardReward|CardRemovalReward)|RewardsCmd\.|AddExtraReward\(|TryModify.*Reward|CardSelectCmd\.(FromDeck|FromSimpleGridForRewards|FromChooseABundle)'
    paths=[str(path) for path in SOURCE.glob('MegaCrit.Sts2.Core.Models.*')]
    result=subprocess.run(['rg','-n',pattern,*paths,'-g','*.cs'],capture_output=True,text=True,check=False)
    assert result.returncode in (0,1),result.stderr
    for line in result.stdout.splitlines():
        file,number,_=line.split(':',2)
        path=Path(file)
        category=next((kind for suffix,kind in [('Events','event'),('Relics','relic'),('Cards','card'),('Powers','power'),('Modifiers','modifier')] if path.parent.name.endswith('.'+suffix)),None)
        if category and not path.stem.endswith('Selector'):
            refs[category,path].append(int(number))
    descriptions=Descriptions('zhs')
    sections=defaultdict(list)
    missing=[]
    for (category,path),numbers in sorted(refs.items()):
        key=path.stem.lower()
        term=index.get((category,key)) or (index.get((category,key.removesuffix('power'))) if category=='power' else None)
        if term is None:
            missing.append(str(path.relative_to(SOURCE)))
            continue
        if category in {'relic','power'}:
            kind=category+'s'
            effect=descriptions.entity_data(kind,term['id']).get('description','')
        else:
            effect={'event':'选择发奖或选牌分支，按当前事件选项执行；奖励结束后回事件或结算房间。',
                    'card':'卡牌结算或其战斗后能力可追加奖励；内容在奖励集合实际生成后公开。',
                    'modifier':'该游戏模式修饰器可生成或改写奖励；需保留该模式条件。'}[category]
        citation='、'.join(f'{path.relative_to(SOURCE)}:{number}' for number in sorted(set(numbers)))
        sections[category].append(f'| {term["zhs"]} | {effect.replace(chr(10)," ").replace("|","／")} | `{citation}` |')
    output=[]
    for category,label in [('event','事件发奖与选牌来源'),('relic','遗物追加、改变奖励或引出选牌'),('card','卡牌来源'),('power','能力来源'),('modifier','游戏模式修饰器')]:
        output += ['','### '+label,'','| 官方名称 | 出现条件或作用 | 核对位置 |','|---|---|---|',*sections[category]]
    if missing:
        output += ['','### 待补名称的来源','',*[f'- `{path}`' for path in missing]]
    (W/'out/strategic-pages/revision4/surface-source-index.md').write_text('\n'.join(output)+'\n')
    print(json.dumps({'sources':sum(map(len,sections.values())),'missing_names':missing},ensure_ascii=False))


if __name__=='__main__':
    main()
