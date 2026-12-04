"""从完成产物生成190局分角色核对表和revision7现状报告。"""

from release_config import path as release_path
import json
import shutil
from collections import Counter
from pathlib import Path

from strategic_json_host import W
from strategic_token_report import summarize

OUT = W / 'out/strategic-pages/revision7'
CHECKS = release_path('STRATEGIC_REVISION7_REPORT_LOCAL_LOCAL_STRATEGIC_REVISION7_CHECKS', 'local/local-strategic-revision7-checks')
ROOTS = [release_path('STRATEGIC_REVISION7_REPORT_LOCAL_LOCAL_STRATEGIC_REVISION7_FULL150', 'local/local-strategic-revision7-full150'), release_path('STRATEGIC_REVISION7_REPORT_LOCAL_LOCAL_STRATEGIC_REVISION7_NEW40_V4', 'local/local-strategic-revision7-new40-v4')]
NAMES = {'Defect': '故障机器人', 'Regent': '储君', 'Silent': '静默猎手', 'Ironclad': '铁甲战士', 'Necrobinder': '亡灵契约师'}


def load(path):
    return json.loads(path.read_text())


def main():
    roles = {}
    failures = []
    for root in ROOTS:
        for result in load(root / 'summary.json'):
            assert result.get('status') != 'error', result
            viewer = load(root / result['key'] / 'viewer.json')
            meta = viewer['meta']
            assert meta['complete']
            role = meta['character']
            stats = roles.setdefault(role, {'games': 0, 'wins': 0, 'floors': [], 'rooms': 0, 'terminal_verified_rooms': 0, 'scenes': Counter(), 'page_types': Counter(), 'turns': Counter()})
            stats['games'] += 1
            stats['wins'] += meta['outcome'] == 'win'
            stats['floors'].append(meta['final_floor'])
            for scene in load(root / result['key'] / 'audit.json'):
                stats['scenes'][scene['status']] += 1
                if scene['status'] != 'equal':
                    failures.append({'key': result['key'], **scene})
            for room in viewer['rooms']:
                stats['rooms'] += 1
                stats['terminal_verified_rooms'] += bool(room['usable'])
                stats['turns'].update(turn['role'] for turn in room['turns'])
                stats['page_types'].update(turn['page_type'] for turn in room['turns'] if turn['role'] == 'user')
    for stats in roles.values():
        stats['floor_distribution'] = summarize(stats.pop('floors'))
    tokens = load(CHECKS / 'token-final.json')
    reference = load(CHECKS / 'runs-final.json')
    report = {'production_started': False, 'scope': '既有150局及新增两角色各20局A10复核，不含8250局生产。', 'roles': roles, 'runs': reference['runs'], 'public_references': load(OUT / 'delivery-audit.json')['public_references']}
    (OUT / 'review-summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    (OUT / 'validation/failed-scenes190.json').write_text(json.dumps(failures, ensure_ascii=False, indent=2) + '\n')
    lines = ['# 局外页面与两角色接入（revision7）', '', report['scope'], '', '**三项检查：190局实际对话22,941/22,941引用可解析；27,973个源页中的618,058/618,058牌实例通过完整可见牌面与引擎费用、升级、重放、变量检查；实际对话内部标记0处。五个公开JSON另有864/864引用通过。**', '', '## 页面与工具', '', '- 不合法调用说明原因和重新调用方式，列表保留已经执行的前缀。满药栏领取返回“药水栏已满：先使用或丢弃一瓶药水，才能领取新的药水”。完整表见[不合法情形与返回](out/strategic-pages/revision7/invalid-examples.md)。', '- 牌组、升级、移除及其他主牌组选牌引用牌组行完整牌面名；相同可见属性可同名，不同费用、数值、重放、升级、附魔分别命名。候选子集一行列出。', '- 同房间资源按变化续接，当前决定整页续接，不输出内部差量协议标记。篝火选项保留效果，去掉重复的可升级目标张数。宝箱只列遗物名称。', '- 新增佩尔之翼卡牌奖励献祭的实际页面与选择；跨幕尚未访问先古、同时有可用药水时，路线首格按真实入幕动作处理。取消号与引擎动作号分别解析。', '', '## 五角色核对', '', '新增两角色采用xver2的v0.113.1权重、v0.111静态内容表和v0.111.1宿主，格式28；原三角色保持v0.111原生权重与格式。两角色各20局取xver2同一批公开复核种子，不入训。', '', '| 角色 | 胜局/局数 | 严格终态相等/全部片段 | 不等/无法编译 | 房间数/终态通过房间 | 终层最小/P25/中位/P75/最大 |', '|---|---|---|---|---|---|']
    for role, chinese_name in NAMES.items():
        stats = roles[role]
        scene = stats['scenes']
        total = sum(scene.values())
        floor = stats['floor_distribution']
        lines.append(f'| {chinese_name} | {stats["wins"]}/{stats["games"]} | {scene["equal"]}/{total}（{100*scene["equal"]/total:.2f}%） | {scene["different"]}/{scene["error"]} | {stats["rooms"]}/{stats["terminal_verified_rooms"]} | ' + '/'.join(str(floor[key]) for key in ('min', 'p25', 'median', 'p75', 'max')) + ' |')
    lines.extend(['', '铁甲战士8/20胜、亡灵契约师9/20胜，与xver2同20种子的胜负、终层及动作数40/40一致。独立重放25,591/25,591步，所选公开候选语义与公开概要一致；155处物理索引变化保留记录。完整300局旧静态表基线分别为166/300、186/300胜。', '', '既有150局严格结果保持13,730/14,160相等、418不等、12无法编译；仅排除start_time/run_time/save_time，win_time、发现记录、实例顺序、RNG与私有袋子继续参与。失败房间保留失败原因。房间“终态通过”尚未应用暂停生产中的水晶球和4096 token训练过滤。', '', '## 长度与待审取舍', '', '使用Qwen3.8-27B分词器，全部user/assistant/tool/auto原文纳入，不筛失败房。现有system与八工具模板仅作长度对照，本轮不定训练system。', '', '| 数据 | 房间数 | 正文中位/P90/最大 | 正文超过4096房数 | 现有完整模板超过4096房数 |', '|---|---|---|---|---|'])
    for version, label in [('revision6_150', 'revision6既有150局'), ('revision7_150', 'revision7既有150局'), ('revision7_review40', 'revision7新增40局')]:
        value = tokens[version]
        stats = value['by_type']['全部房间']
        body_long = sum(row['tokens'] > 4096 for row in value['details'])
        template_long = sum(row['template_tokens'] > 4096 for row in value['details'])
        lines.append(f'| {label} | {value["rooms"]} | {stats["median"]}/{stats["p90"]}/{stats["max"]} | {body_long}/{value["rooms"]} | {template_long}/{value["rooms"]} |')
    lines.extend(['', '整页续接使少数多次购买的商店反复显示完整货架；既有150局的4个商店房正文超过4096，最长7653 token。逐房和全部房型分布见[token-final.json](out/strategic-pages/revision7/token-final.json)。页面审核时需决定是否继续压缩商店续页。', '', '## 浏览文件与覆盖', '', '`out/strategic-pages/revision7/viewer/`仅五个JSON：'])
    for path in sorted((OUT / 'viewer').glob('*.json')):
        lines.append(f'- [{path.name}](out/strategic-pages/revision7/viewer/{path.name})')
    lines.extend(['', '样例包括18类真实界面各3例、10个不同事件，以及四个完整对局。最新样例见[界面样例](out/strategic-pages/revision7/最新界面样例.md)。战后删牌目录与目标页使用明确标注的公开页面夹具；40局未自然出现该奖项，夹具不计入实打或老师示范。', '', '## 证据与复跑', '', '完整190局执行、两个先古前缀、40局原生轨迹、逐步对照、检查、源码与文档定本在`revision7/validation/`。`review-summary.json`为各角色核对表，`source-final.json`与`native-attributes.json`检查命名，`runs-final.json`检查引用及标记，`public-final.json`检查公开边界和逆解析，`completion-audit.json`汇总验收。', '', '复跑入口为`ours/prepare_strategic_xver7.py`、`strategic_revision7_capture.py`（固定40局复核）、`strategic_reward_pair_batch.py`（共享页面及工具管线）。生成命令与输入哈希见`revision7/validation/`。', '', '8,250局生产未启动，待负责人审核页面后另行放行。'])
    text = '\n'.join(lines) + '\n'
    (W / 'STRATEGIC_PAGES.md').write_text(text)
    (OUT / 'STRATEGIC_PAGES.md').write_text(text)
    for name in ('source-final.json', 'native-attributes.json', 'runs-final.json', 'reference40.json', 'action-parity40.json', 'token-final.json', 'token-final.md'):
        shutil.copyfile(CHECKS / name, OUT / name)
    print(json.dumps({'roles': roles, 'production_started': False}, ensure_ascii=False))


if __name__ == '__main__':
    main()
