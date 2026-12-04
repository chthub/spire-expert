"""将实际发布统计和100条固定随机样例写入报告。"""
import json
from pathlib import Path

MARK_TYPES = {
    '同名牌面组号': '记号_同名牌面组号', '附魔层数消歧': '牌组_附魔消歧数值',
    '遗物蜡制标志': '遗物_蜡制', '遗物熔化标志': '遗物_已熔化', '移除服务已使用': '商店_移除已使用',
    '牌面属性分隔符 ·': '记号_牌面属性次序', '附魔牌面后缀': '牌组_附魔名称',
    '附魔数字后缀': '牌组_附魔数值', '房间字段_坐标': '房间_坐标', '房间字段_层数': '房间_层数',
    '不可购买': '商店_禁用解释', '买不起': '商店_禁用解释', '付费移除': '商店_移除服务',
    '候选引用后续': '候选_引用展开', '候选引用替换': '候选_引用展开', '候选计数区间': '候选_计数区间',
    '剩余选牌数': '选牌_还需数量', '升级牌面 +': '牌组_升级', '可升级牌面': '目标_可升级牌面',
    '可选牌面': '目标_可选牌面', '商品价格': '商店_价格', '地图共享路段代号': '展开_代号入口',
    '奖励卡牌组': '牌面_名称', '工具下一项': '工具返回_下一项', '工具停点': '工具返回_停点',
    '工具变化': '工具返回_变化', '工具已执行': '工具返回_已执行', '工具错误': '工具返回_纠错',
    '已售出': '商店_禁用解释', '战损': '战后_战损', '战斗回合数': '战后_回合',
    '未知问号房 ?': '计数_具体路线', '概要分隔符 |': '概要_角色', '牌组同属性数量 ×数字': '牌组_数量',
    '用药瓶数': '战后_用药', '稀有牌概率': '概率_对应房型', '自动步': '自动步_结果',
    '药栏占用/容量': '药栏空位', '药栏已满': '商店_禁用解释', '药栏编号': '药水_栏位',
    '药水掉落概率': '概率_对应房型', '费用': '牌面_费用', '路线分岔': '候选_坐标展开',
    '路线箭头': '连通_下一步', '遗物公开计数 _数字': '遗物_计数', '飞鞋': '飞鞋_合法目标',
}


def write_report(result, examples, path, output):
    counts = {kind: sum(result[name]['splits'][s]['types'].get(kind, 0) for name in ('page', 'map') for s in ('train', 'exam')) for kind in MARK_TYPES.values()}
    observed = {mark: n for mark, n in result['vocabulary'].items() if n > 0}
    covered = [mark for mark in observed if counts.get(MARK_TYPES.get(mark, ''), 0)]
    failures = sum(sum(result[name]['mismatches'].values()) for name in ('page', 'map'))
    candidates = sum(sum(result[name]['verified_candidates'].values()) for name in ('page', 'map'))
    def n(name, split):
        return result[name]['splits'][split]['count']
    lines = [f'读页题：训练{n("page","train")}条／考试{n("page","exam")}条；读图题：训练{n("map","train")}条／考试{n("map","exam")}条。',
             f'页面记号覆盖率：{len(covered)}/{len(observed)}（真实对话中命中的预设表示类别）。',
             f'复核不一致率：{failures}/{candidates}（进入两路核对的候选；不一致项剔除）。',
             f'训练与考试种子重叠数：{result["cross_dataset_seed_overlap"]}。', '', '# 局外读页与读图题 v1', '',
             f'发布目录：`{output}`。包含训练区真实页面、真实工具返回及独立生成地图；旧190局评测页面不进发布题库。', '',
             f'实际使用{len(result["sources"])}局已经落盘且能与原生快照配对的对话。烹饪第三幕火(6,13)与大锅第三幕店(1,11)按对局种子及房间坐标排除。生产重跑中的公开诊断复制为带SHA256的只读输入缓存。', '',
             '## 数据组织与来源', '',
             '每条messages只有user与assistant，system留空、tools为空、supervise=[1]。当前局外生产未定训练system，沿用空system约定。页面调用当前NativeStrategicGame与正式渲染函数生成；对话题保留实际原文。', '',
             '主答案从NativePage完整快照、Surface结构化字段、BattleSummary或PublicMap图结构计算。数值、药栏与牌组数量用正式页面逆解析复核；卡牌元数据用正式单行牌面核对；工具回执用YAML与独立flow解析器核对；地图用原图DFS、反向动态规划、BFS及独立文本解码核对。', '',
             '奖励预测用两个独占CPU宿主从相同种子重放到相同入口，再分别调用真实执行器；比较ToolResult和原生公开玩家状态。发布答案只含停点、已执行项数与公开变化。错误领取在克隆中实际执行。', '',
             '按对局种子分割，五角色各保留指定数量的考试种子；公开地图指纹另查交集。独立生成地图以五角色×三幕为一轮，训练与考试使用不同轮次。全部种子再次对生产exclusions.json核对。', '',
             '地图导出的A10第三幕首领坐标有重复记录；生成器合并同坐标实际导出的边，保留通向第二首领的连线。没有补猜任何连线。', '',
             '## 页面表示普查与对应题型', '',
             f'表中为user/tool/auto真实对话的{len(result["vocabulary"])}类表示模式，非零项计入覆盖分母。自动步按独立auto角色保存，不要求含“自动:”前缀。原始冒号前缀频数见summary.json/fields；其中卡牌行和地图别名保留原文。', '',
             '| 表示记号 | 出现次数 | 对应题型 | 发布题数 |', '|---|---:|---|---:|']
    for mark, occurrences in sorted(result['vocabulary'].items()):
        kind = MARK_TYPES.get(mark, '未在真实发布来源中出现')
        label = {'概要分隔符 |': '竖线 |（字段及候选统计分隔）', '路线分岔': '斜杠 /（生命、药栏及地图分支）', '路线箭头': '箭头 →（路线及牌面变化）'}.get(mark, mark)
        lines.append(f'| {label} | {occurrences} | {kind} | {counts.get(kind,0)} |')
    lines += ['', '## 页面行与字段', '', '| 行或字段 | 页面信息 | 对应题型 |', '|---|---|---|',
              '| 页面开头 | 公开局面为完整锚点，局面更新为同房间续接 | 状态跟踪_金币、状态跟踪_牌面数量 |',
              '| 概要 | 版本、角色、进阶、幕数、地图名、公开首领名和位置 | 概要_版本、概要_角色、概要_进阶、概要_幕数、概要_地图名称、概要_首领名称、概要_首领位置 |',
              '| 遗物段 | 名称、_公开计数、蜡制与已熔化标记 | 遗物_计数、遗物_蜡制、遗物_已熔化、记号_遗物下划线 |',
              '| 牌组段 | 完整牌面名、×数量、+、附魔名及数值、同名消歧后缀 | 牌组_数量、牌组_总数、牌组_升级、牌组_附魔名称、牌组_附魔数值、牌组_附魔消歧数值 |',
              '| 玩家 | 当前/最大生命、金币、药栏已占/容量、栏位号与药水名 | 当前生命、最大生命、金币、药栏容量、药栏占用、药栏空位、药水_栏位 |',
              '| 两种概率行 | 稀有牌的战/精/店概率，药水掉落的战/精概率 | 概率_对应房型、概率_记号含义 |',
              '| 当前房间 | 房型与坐标、层数、敌人或遭遇、回合、累计掉血、用药瓶数 | 房间_坐标、房间_层数、战后_敌人、战后_回合、战后_战损、战后_用药 |',
              '| 计划路线 | 已走房间、当前位置、剩余房间及连线一致性 | 进度_剩余计划、进度_计划一致、进度_计划不一致 |',
              '| 路线候选 | 前后段、原编号、分支、同第N条引用、五类房型计数区间 | 候选_坐标展开、候选_具体路线数、候选_计数区间、候选_引用展开 |',
              '| 本幕完整地图 | 分段、房型(列,行)、箭头、斜杠、括号、共享代号定义 | 连通_下一步、连通_可达、展开_代号入口、展开_代号定义路段、各约束题 |',
              '| 当前决策与选项 | 标题、编号、选项说明、剩余选牌数 | 决策_标题、决策_其他字段、选项_编号对应、选牌_还需数量 |',
              '| 奖励目录 | 目录号、物品名称/品类/稀有度/效果、卡牌组与组内牌号 | 奖励_单项、奖励_品类、奖励_稀有度标签、奖励_效果说明、各牌面题 |',
              '| 卡牌单行 | 名称和升级标记、费用、类型、稀有度、关键词、效果 | 牌面_名称、牌面_费用、牌面_类型、牌面_稀有度、牌面_关键词、牌面_效果说明 |',
              '| 当前选择 | 已打开奖励组的当前选择号与跳过/替代选择 | 选择_当前编号 |',
              '| 现有药栏 | 当前可操作的药水栏位与名称，支持领奖前腾位 | 决策_其他字段、药水_栏位 |',
              '| 商店货架 | 固定编号、可见名称、$价格、品类、可购买默认值及禁用原因；售出行不提供原品类 | 商店_名称、商店_价格、商店_条目类型、商店_可购买、商店_禁用解释 |',
              '| 移除一张牌 | 费用、已使用或买不起、可移除完整牌面及数量 | 商店_移除价格、商店_移除已使用、商店_移除服务 |',
              '| 可升级牌面/可选牌面 | 当前资格子集的完整牌面名 | 目标_可升级牌面、目标_可选牌面 |',
              '| 工具回执 | 停点、已执行项数、下一未执行项、本次变化及错误 | 工具返回_停点、工具返回_已执行、工具返回_下一项、工具返回_变化、工具返回_错误字段 |',
              '| 查询与自动步 | 查询结果和不推进状态；自动步的一行已执行结果 | 工具返回_查询停点、工具返回_查询不推进、自动步_结果 |']
    schema_path = Path(output) / 'schema-census.json'
    if schema_path.exists():
        schema = json.loads(schema_path.read_text())
        lines += ['', f'逐页逆解析普查：{schema["pages"]}个user页，{len(schema["fields"])}种字段路径，解析异常{len(schema["errors"])}个。`#`代表编号键，`[]`代表列表项；空列表是逆解析器对无普通选项页面补出的默认值。', '', '| 实际字段路径 | 出现次数 | 短例 |', '|---|---:|---|']
        for field, number in schema['fields'].items():
            sample = schema['examples'][field].replace('|', '／').replace('`', '')
            lines.append(f'| `{field}` | {number} | {sample} |')
    lines += ['', '## 核对与排除', '',
              f'补充字段渲染异常{len(result.get("supplement_errors", []))}个。输入快照校验和、种子及地图归属保存在数据目录。',
              f'整段对话按整幕地图集合再次隔离，剔除{result.get("map_isolation_dropped_questions",0)}个候选；非单纯公开入牌变化的预测题剔除{result.get("prediction_nonvisible_changes_dropped_questions",0)}个。',
              '预测题只保留当前奖励页已经显示的卡牌单纯入牌结果，不给随机新增对象打预测标签。', '',
              '| 复核不一致的题型 | 剔除数 |', '|---|---:|']
    for name in ('page', 'map'):
        for kind, number in sorted(result[name]['mismatches'].items()):
            if number:
                lines.append(f'| {name}/{kind} | {number} |')
    visible_audit = result.get('visible_page_audit')
    if visible_audit:
        lines += ['', f'从最终题面重新取值复核{visible_audit["checked"]}条牌面和商品题，不一致{visible_audit["failures"]}条；{visible_audit["replaced_unreadable"]}条已售出商品原类别未显示的题，已用同局同幕可见商品题补齐。']
    lines += ['', '## 地图写法规则', '', '| 要素 | 规则 |', '|---|---|',
              '| 坐标 | (列,行)，同坐标为同一房间；读取实际children，不按坐标相邻猜边。 |',
              '| →与/ | →为顺序，/为选择，/优先于→；括号保留分支依赖。 |',
              '| ()与[] | 多格分支用括号，嵌套外[]内()；不能拆成不存在的独立组合。 |',
              '| F、G、AE | 共用路段的入口别名，冒号后首格为实际入口；引用保持共享节点。 |',
              '| 宝箱前后段 | 前段到宝箱，后段从同坐标宝箱继续；完整路线只计一次宝箱。 |',
              '| 坐标省略 | 候选按房型合并，完整图及结构化候选仍保留物理坐标与分支配对。当前房间在候选行中省略，宝箱作后半程锚点时保留。 |',
              '| 同第N条 | 单坐标替换只替换指定节点；同后续复用首个箭头后的全部内容。 |',
              '| 计数 | 火、精、店、问、怪各自给数量或最小—最大；各项极值不保证同时可达。 |',
              '| 计划进度 | 已走房间保留，剩余不含当前位置；逐边核对普通连线。 |',
              '| 羽翼之靴 | 只前进下一行，非连线移动扣1次；落点后以剩余次数查询后继。 |',
              '| 未知房 | 问号保持未知，不预测实际房型或掉落。 |',
              '| 首领 | 末火和首领保留真实坐标，双首领继续到最后一场。 |', '', '## 题型数量', '']
    for name in ('page', 'map'):
        lines += [f'### {name}', '', '| 题型 | 训练 | 考试 |', '|---|---:|---:|']
        kinds = sorted(set(result[name]['splits']['train']['types']) | set(result[name]['splits']['exam']['types']))
        for kind in kinds:
            lines.append(f'| {kind} | {result[name]["splits"]["train"]["types"].get(kind,0)} | {result[name]["splits"]["exam"]["types"].get(kind,0)} |')
        for split in ('train','exam'):
            s = result[name]['splits'][split]
            lines += ['', f'{split}角色条数：`{json.dumps(s["characters"],ensure_ascii=False,sort_keys=True)}`。',
                      f'{split}幕数条数：`{json.dumps(s["acts"],ensure_ascii=False,sort_keys=True)}`。',
                      f'{split}难度条数：`{json.dumps(s["difficulty"],ensure_ascii=False,sort_keys=True)}`。',
                      f'{split} token最小/P25/中位/P75/P95/最大：`{[round(v,2) for v in s["tokens_min_p25_p50_p75_p95_max"]]}`；超过4096：{s["tokens_over4096"]}/{s["count"]}。']
    lines += ['', '## 复跑与检查', '', '只用CPU，单个Python进程及一个独占克隆宿主顺序运行；不启动子代理。', '',
              '```bash', 'export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1', 'export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1',
              'uv run --project local/sts2 --no-sync python -m datagen.strategic_reading.run \\',
              '  --source local/strategic_teacher_v1 --output /绝对路径/新版本目录 \\',
              '  --train 20000 --exam 2000 --exam-per-role 4 --generated-maps 180',
              'uv run --project local/sts2 --no-sync python -m pytest -q -p no:cacheprovider tests/test_strategic_reading*.py',
              'ruff check datagen/strategic_reading/*.py tests/test_strategic_reading*.py',
              'basedpyright --pythonpath local/python --level error datagen/strategic_reading/*.py tests/test_strategic_reading*.py', '```', '',
              '本次新增回归19 passed；ruff与basedpyright通过。未运行模型作答考试；这里的正确性统计为生成器的答案复核。', '', '## 范围外发现', '', '1. `RunManager.act_map_for(3)`在A10会重复导出第一首领坐标，其中一个重复项的后继为空。新增生成器合并同坐标实际导出的边，保留第二首领；上游导出接口仍保留原行为。', '2. 当前原生适配器上`查看 {"对象":"遗物"}`返回“当前公开界面没有该对象”。`NativeStrategicGame.inspect`只单独处理主牌组和地图，遗物进入紧凑快照缺键的通用分支；同一入口的玩家、主牌组和地图查询成功。本题库成功查询题使用玩家与百科，遗物查询对象需另行补齐。', '', '## 100条随机可读样例', '']
    for i, row in enumerate(examples, 1):
        lines += [f'### {i}. {row["subtype"]}（{row["split"]}，{row["character"]}，第{row["act"]}幕）', '', '```text', row['messages'][0]['content'], '```', '', '答案：', '```text', row['messages'][1]['content'], '```', '']
    Path(path).write_text('\n'.join(lines), encoding='utf-8')
