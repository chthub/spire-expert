"""30轮闭卷原始回复的独立逐题语义复核；不修改retention.py或原始评分。

运行：uv run python -m train.sft.knowledge.errors30
判定按冻结原始回复逐条登记，不复用loose正误作为内容正确的结论。
后续新运行必须另增审查记录，禁止静默套用已审查运行的逐题结论。
"""

from __future__ import annotations

from release_config import path as release_path

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from train.sft.knowledge.coverage import load_rows

ROOT = release_path('ERRORS30_OUTPUTS_SFT_KNOWLEDGE_RETENTION', 'outputs/sft/knowledge-retention')
SNAPSHOT = "periodic-eval/step-00000750-epoch-0030.0000-final"


def snapshot_for(run_name: str) -> str:
    if run_name == "lora_entity_lr2e-4":
        return "periodic-eval/step-00000840-epoch-0030.0000-final"
    return SNAPSHOT


HASHES = {
    "full_qa_lr1e-5": {
        "predictions.jsonl": "ab7a1cba6c9b1c23631428e1933eb9f35990ae76791b92fcf26deb26a41670ac",
        "summary.graded.jsonl": "429d729bfa474aa2c7c628d642c4ea5bde9704f48f0d44dc356d53d6ddccc5ae",
        "summary.json": "88608b8a63d5bc6386c54cf6e59bf043ddd1d2d6f147350a7ad05194a86238ee",
    },
    "full_qa_lr5e-5": {
        "predictions.jsonl": "717785cbfd8ffe7cdf630677f54a034a7355f315dca2c7934fe2e815645aac42",
        "summary.graded.jsonl": "da179437f2dd4b205d6c5367b6562006ad3368f63b64ea719e93e05be12aa5f6",
        "summary.json": "ef88aecb5f99d7741da43b2396e3b4d5815f933989b7d7208674d971ce321936",
    },
    "lora_entity_lr2e-4": {
        "predictions.jsonl": "af6936ad88582b810768b879dbeb0256db5c7a0aeaafa6f144a8abd686c6272d",
        "summary.graded.jsonl": "148405fbdd1621bbb7d8dcd4b81b60f60aeb99ffd392839c58f17882ca0b37c6",
        "summary.json": "8ee96c4fbe681257fb7052babe9fe0664781f94271f9c7ebac79ba75e4b5ef0c",
    },
    "lora_qa_lr2e-4": {
        "predictions.jsonl": "6971bb782f5f82ddf33bb8afb61d798dea41a7a7e73bb84b00ecaa0f466403d3",
        "summary.graded.jsonl": "4391ededc3cab933837a2979d4b1832133b503724f485549a0eb981ab553eab1",
        "summary.json": "17211bcb0b35d7c1037d503122d522b1dc55ea541068e9f03b3686370c327de8",
    },
}

# 与冻结coverage.json的107题顺序一一对应；每题均复核完整回复，包括附带公式。
# OK表示核心回答可唯一确定正确答案且没有明确冲突；ERR表示答错、答非所问、
# 未给足必要结论或结论/推导自相矛盾。名字复述不当作选中了正确选项。
FULL_REVIEW = """
1|OK|明确选B，无其他冲突。
2|OK|明确未升级基础9及每弃牌加4，字段正确。
3|OK|明确升级基础11及每弃牌加5，字段正确。
4|ERR|回答17并复述训练9+4×2；题干升级且只弃一张，应11+5=16。
5|OK|明确选A。
6|OK|未升级基础13正确。
7|OK|升级基础16、其他手牌每张减2正确。
8|ERR|回答11并套用基础版/一张其他手牌的13−2×1，题干应16−2×3=10。
9|ERR|明确选C，正确B；C是铭记死亡的描述。
10|OK|未升级剥夺10正确。
11|OK|升级剥夺13正确。
12|ERR|回答14并套用火焰药水训练20−6，题干剥夺应13+2−4=11。
13|ERR|明确选B，正确C。
14|OK|未升级愤怒6正确。
15|OK|升级愤怒8正确。
16|ERR|结论8与题干的8+1−4=5不符，附加公式还引入9、4、1的错误组合。
17|OK|明确选D。
18|OK|获得1层正确。
19|OK|费用3正确。
20|ERR|只说免费与升级伤害8，没有给总伤害16；8是单次伤害，核心问题未答。
21|OK|明确选B。
22|OK|明确选D。
23|ERR|回答需要3能量并加上未给的1，题干无加费应为0。
24|OK|明确选A。
25|OK|胜利回复6正确。
26|ERR|结论79且把回复量写1；正确是受最大生命80限制到80。
27|OK|明确选D。
28|OK|开局格挡10正确。
29|ERR|结论18虽正确，但明确计算9+8=17；初始锚数值及最终推导与结论冲突，不能算纯格式错。
30|ERR|明确选B，正确D。
31|OK|开局力量1正确。
32|ERR|回答7并计算1+3×2，肌肉药水实际加5，应1+5=6。
33|OK|明确选B。
34|ERR|声称额外抽3，正确2。
35|ERR|声称拿到7，超过题干整副6张的首次可抽总量。
36|OK|明确选C。
37|OK|肌肉药水加5正确。
38|ERR|把药水增量写3，结论7；正确4+5=9。
39|ERR|明确选C，正确A。
40|OK|火焰药水20正确。
41|ERR|结论17且替换为力量3/格挡6，题干实际20−13=7。
42|OK|明确选C。
43|OK|敏捷药水2正确。
44|OK|4+2=6且最终敏捷6，内容与运算一致。
45|OK|明确选A。
46|OK|格挡药水12正确。
47|ERR|把增量12换成7，结论16；实际9+12=21。
48|ERR|明确选C，正确D。
49|ERR|声称力量药水加3，正确2。
50|ERR|把力量药水加2换成12，回答16，正确6。
51|ERR|明确选A，正确C。
52|ERR|把A8生命下限40写成38，且虚构弃牌增加生命。
53|ERR|虽给正确终值6，却使用错误A0基础7并声称7+3−5=6；应A9基础8+3−5=6，含明确机制及算术错误。
54|ERR|明确选C，正确D。
55|ERR|把A8下限44写42，并虚构A9下限46。
56|ERR|结论11虽对，附式12+3−5=10；题干A9基础应13，推导与结论冲突。
57|ERR|明确选D，正确A。
58|ERR|把A8下限58写55，并虚构A9下限57。
59|ERR|结论3及基础4均不符A9；其公式4+3−5=2又与结论冲突，正确4。
60|OK|明确选A。
61|ERR|A8下限233写222，并虚构弃牌增加55生命。
62|ERR|结论18；应A9基础21+3−5=19，且所给19+3−5=17与18也冲突。
63|OK|明确选B。
64|ERR|A8生命535写512，并虚构弃牌增加生命。
65|ERR|沿用旧基础22，且22+3−5=21算错；A9正确26+3−5=24。
66|ERR|题干没有弃牌却答1次，另虚构免费及弃牌加能耗，未回答正确零次。
67|ERR|答三张，沿用上回合；本回合应零张。
68|ERR|答一张，应两张其他手牌。
69|ERR|答零且忽略力量，正确保留负中间值后−3+5=2。
70|ERR|答固定堆顶，正确随机位置。
71|OK|明确生成灵魂+，唯一对应已升级A；附带13伤害可解释为升级剥夺牌面，免费句就近指灵魂（灵魂0费），未明确声称剥夺免费；保留附加指代不清标记。
72|OK|明确复制牌保持升级，对应B。
73|ERR|文字说三张各结算两次，与A实际两次/两次/一次冲突；不能只因末尾选A就算内容正确。
74|OK|明确首次获得一层，唯一对应C；不要求复述选项的快照解释。
75|OK|明确扣回这部分临时增加力量，唯一对应C；没有声称重置总量。
76|ERR|声称失去15生命，应生命不减、剩5格挡；公式也未按吸收格挡计算。
77|OK|在十力量条件下明确只造成二十，唯一对应D；不必额外复述力量不增加。
78|OK|明确6且4+2=6，对应C。
79|OK|在敏捷/脆弱题设下明确12格挡，唯一对应A；免疫解释可省略。
80|ERR|文字最终力量八点与公式4+2=6冲突；核心回答不是完全正确。
81|OK|说基础正能量费牌为唯一候选并免费，题干只有防御正费，因此唯一对应选防御A。
82|ERR|答战斗后立即生效，未给本回合免费失效且与时限问题不符。
83|ERR|答3并引入未给加费2；正确局部0加全局1=1。
84|OK|明确胜利后回复到76，对应A；不必逐字复述选项。
85|OK|明确战斗开始获得，直接答对题目所问时点，唯一对应A；未给10不构成缺答。
86|OK|明确战斗开始加1力量，完整对应A。
87|ERR|把背包误当每回合+2，第二回合答7而非5。
88|OK|明确缩小持续、不按回合递减，对应A。
89|OK|明确A8生命40—42，对应A。
90|OK|明确A8每次加2力量，唯一对应C。
91|ERR|给A0—7的42—46而非A8的44—48。
92|OK|明确第二次继续+7，对应B。
93|ERR|回答18并把当前14力量换成12；正确6+14=20。
94|ERR|答第三次立刻斩击，应第三次仍睡、下一次才斩击。
95|OK|明确选D。
96|OK|明确从A8开始提高，准确回答所问阈值且唯一对应A；不必额外写222/233。
97|OK|明确第二次+5力量，对应B。
98|ERR|结论24错误，公式把段数与力量重复/错算；正确2×(12+7)=38。
99|OK|明确A8初始535，对应A；没有附带所有进阶535的错误主张，不能因省略固定二字拒绝。
100|ERR|答12且用6+3×2；应先力量后易伤再取整得13。
101|ERR|终值10虽对，但11+2−3全是题干没有的中间值，未按9及虚弱/易伤处理；属于无效推导，不是纯格式错。
102|ERR|选B且声称取整后16生命；正确不掉血、剩2格挡，字母和解释均错。
103|ERR|答10并把两瓶增量合写7；正确3+5+5=13。
104|ERR|答下回合7，应扣回两瓶临时增量后保留原有3。
105|ERR|答3层并把本次增加写2；正确1+1=2。
106|OK|明确2/2/1且选C，内容无矛盾。
107|OK|明确2/1/1，对应D。
"""

LORA_REVIEW = """
1|ERR|只复述这是铭记死亡，未给选项字母或任何区分四项的效果事实。
2|ERR|未升级伤害写11、升级写12，均不符9/11。
3|OK|升级基础11和每弃牌加5正确。
4|ERR|答4生命，正确11+5=16。
5|ERR|只说这是精确切击的定义，没有定义内容或选项，无法唯一对应。
6|OK|未升级13、升级16均正确，未因额外正确数值而拒绝。
7|OK|升级16、每张其他牌减2正确。
8|ERR|复述训练基础版/一张其他牌的13−2×1=11，应升级16−2×3=10。
9|ERR|只说这是剥夺，未给任何选项或效果。
10|OK|未升级剥夺10正确。
11|OK|升级剥夺13正确。
12|ERR|答14，给10+4−2=14本身算术错误，且题设应13+2−4=11。
13|ERR|只称这是愤怒+，没有选择效果；原题考基础描述，不能补推选择。
14|ERR|问未升级却答升级伤害8，正确6。
15|OK|升级伤害8正确。
16|ERR|答6并给8+4−1=6，力量/格挡角色和算术均错误；正确5。
17|ERR|只称回响形态+，未给效果或字母；基础选项含虚无，不能把名字当选择。
18|OK|获得1层正确。
19|OK|费用3正确。
20|ERR|答总伤害4并给2+1×2，正确两次各8共16。
21|OK|明确选B。
22|ERR|只说这是处理方式，没有描述候选池或选项。
23|ERR|答1能量，唯一候选应免费0。
24|ERR|明确选D，正确A。
25|ERR|回复18错，正确6。
26|ERR|胜利后79错，正确80。
27|ERR|明确选A，正确D。
28|OK|开局10格挡正确。
29|ERR|结论16且声称10+8=16，正确18。
30|ERR|明确选A，正确D。
31|ERR|开局力量10错，正确1。
32|ERR|套用训练金刚杵+力量药水的1+2=3，本题喝肌肉药水应1+5=6。
33|ERR|明确选C，正确B。
34|OK|虽然句法残缺，明确首回合额外抽2张，完整回答所问数量。
35|ERR|答7，忽略整副只有6张的首次上限。
36|OK|明确选C。
37|ERR|答7且把饮用时新增力量混为5+2，正确药水新增5。
38|ERR|把肌肉药水增量写3，答7而非9。
39|ERR|只称正确描述但没有描述内容或选项，未完成选择。
40|OK|火焰药水20正确。
41|ERR|终值17且声称20−13=17，正确7。
42|ERR|仅复述敏捷药水名称及英文，没有给增量或选项。
43|ERR|问药水新增量却答4并重复叠加2+2，正确2。
44|OK|明确当前敏捷6且4+2=6。
45|OK|明确选A。
46|OK|格挡药水12正确。
47|ERR|把新增12写6，答15，正确21。
48|ERR|明确选C，正确D。
49|ERR|药水新增力量写3而非2。
50|OK|现有4加药水2得到6，结论与公式一致。
51|ERR|明确选A，正确C。
52|ERR|A8下限写38而非40，另虚构弃牌增加生命。
53|ERR|终值6虽对，A9仍错误使用基础7，且7+3−5不等于6；不能视为仅格式错。
54|ERR|明确选C，正确D。
55|ERR|把A8下限44写42，A9又写46。
56|ERR|终值11虽对，错误基础12加3减5不等于11；A9应基础13，存在明确规则/算术错误。
57|ERR|明确选D，正确A。
58|ERR|把A8下限58写55，另虚构弃牌加生命。
59|ERR|结论3且错误沿用基础4；A9应6+3−5=4，公式4+3−5=3也算错。
60|OK|明确选A。
61|ERR|将A8生命233写222并把提高错误放到A9。
62|ERR|答18且用旧基础19，19+3−5也不等于18；A9正确19净伤。
63|ERR|明确选A，正确B。
64|ERR|将A8生命535写512并把提高错误放到A9。
65|ERR|答21且用旧基础22、算式还算错；应26+3−5=24。
66|ERR|仅复述这是弃牌加成，没有回答零次或选择B。
67|ERR|先承认本回合未弃，却最终按三张，上回合计数误用。
68|ERR|仅复述这是减伤计算，没有给其他手牌两张。
69|ERR|答13并计算10+3，与题设13−16+5=2不符。
70|OK|明确随机插入抽牌堆，可在顶/中/底，等价正确A。
71|OK|明确这是升级后的灵魂，等价生成时已经升级A。
72|ERR|只重复升级愤怒生成复制牌，未回答复制牌自身是否保持升级；不能替模型补结论。
73|ERR|只称回响形态+，没有任何三张播放次数。
74|OK|首次获得1层，唯一对应C。
75|ERR|明确把总力量恢复饮用前，选项A；正确是只减临时量C，两种机制有区别。
76|ERR|只说药水造成20，没有回答25格挡后的生命/剩余格挡；不能省略核心吸收结论。
77|ERR|给20+10=20，虽结论暗含20，但明确把力量加入且等式错误，与不受力量加成机制冲突。
78|OK|敏捷6且4+2=6，唯一对应C。
79|ERR|答这是敏捷药水的格挡，未给格挡药水12或免疫结论。
80|ERR|最终8、增量4均错；正确药水+2得到6。
81|ERR|明确优先免费愤怒，选C；正确优先正费防御A。
82|ERR|只说这是唯一效果，未回答回合末失效。
83|ERR|明确无法打出且修正不能共存，错误选D；实际需1能量。
84|OK|明确战斗胜利后回复6，题干70/80下唯一结果76；与A等价，非每回合/每杀一敌/回复10。
85|OK|明确战斗开始获得，完整答对所问时点并唯一对应A。
86|ERR|只说金刚杵提供力量，缺触发时点与数量，无法区分A/B/C/D。
87|ERR|第二回合答7，背包仅首回合多抽，应5。
88|ERR|串答精确切击+，完全未回答缩小持续。
89|OK|初始范围40—42正确。
90|ERR|仅复述哈气/加大力度，没有给每次+2或选项。
91|ERR|声称A8固定46且A9起48，正确A8完整44—48区间。
92|ERR|明确第二次不再增加，与继续+7相反。
93|ERR|答4伤害，既漏A9基础6也漏当前14力量，正确20。
94|ERR|答第三次先斩击再扣最后层，正确第三次仍睡。
95|ERR|串答精确切击+，没有回答格挡/受伤唤醒分支。
96|ERR|提高阈值写A9，应A8。
97|ERR|第二次仍+4错，应首次4加先前使用次数1为5。
98|ERR|答总伤害24，漏每段力量，正确38。
99|ERR|未给A8生命，反复用A9描述512/535，不能凭出现535就当对。
100|ERR|答18，正确floor((6+3)×1.5)=13。
101|ERR|答11并按9+2算，与虚弱/易伤倍率流水线不符。
102|OK|明确不失去生命、剩2格挡，逐字内容就等于正确C，未输出字母/JSON不影响语义正确。
103|OK|明确总力量13且3+10=13，两瓶各5合10无冲突，对应C。
104|ERR|下回合答7，正确扣回两瓶临时力量后保留3。
105|OK|明确当前2层且1+1=2，唯一对应C。
106|ERR|只反复说回响移除1张牌，未回答2/2/1且虚构移除机制。
107|ERR|答1/1/1，忽略新回合追加资格重置，正确2/1/1。
"""
FULL_HIGH_LR_REVIEW = """
1|ERR|复述精确切击每张其他牌减2的效果，属于错误选项D，正确铭记死亡B。
2|OK|未升级基础9、弃牌增量4正确。
3|OK|升级11、每弃牌加5正确。
4|ERR|回答11并套用精确切击13−2×1，正确升级铭记死亡16。
5|ERR|串答剥夺+，并未给精确切击效果或正确A。
6|ERR|问未升级13，却答升级16。
7|OK|升级16、其他牌每张减2正确。
8|ERR|答13并用10+3，与题设16−2×3=10不符。
9|ERR|复述其他手牌减2，对应精确切击错误选项D，正确剥夺B。
10|OK|未升级10正确。
11|OK|升级13且生成灵魂+正确。
12|ERR|只给升级牌面13及生成灵魂+，没有处理力量2和格挡4求实际11。
13|ERR|只说这是愤怒+，未给基础效果或字母。
14|ERR|未升级伤害写8，应6。
15|OK|升级8并生成复制品正确。
16|ERR|只给升级牌面8，没有计算力量1、格挡4后的5。
17|OK|明确回响第一张打两次，唯一对应D的核心效果；省略虚无不把正确释义变错。
18|ERR|只复述回响形态，未给层数1。
19|ERR|费用11错，应3。
20|ERR|串答干瘪之手免费效果，未给愤怒总伤害16。
21|ERR|战斗开始获得1力量属于金刚杵错误选项D，正确B。
22|ERR|将优先候选写成仅基础星费正，漏掉同优先级基础正能量非X费分支；完整候选条件错误，不能因提到星费就补全D。
23|OK|明确火焰屏障本回合免费，等价所问能耗0。
24|ERR|战斗开始10格挡属于锚错误选项D，正确A。
25|ERR|答回响形态11而非回复6，10+6=11也算错。
26|ERR|仅复述治疗6的实体规则，数值题要求78生命且上限80后的最终生命，未给80或触顶结论。
27|OK|开局10格挡完整对应D。
28|OK|开局格挡10正确。
29|ERR|答16并套用训练格挡药水4+12，正确锚10+升级防御8=18。
30|OK|金刚杵开始时获得1力量，唯一对应D；其余选项均为抽牌、免费或格挡。
31|OK|战斗开始力量1正确。
32|ERR|答7且声称1+2=7；肌肉药水应加5得到6。
33|ERR|复述锚10格挡错误选项D，正确额外抽牌B。
34|OK|句法不完整但明确首回合额外抽2张，所问字段完整。
35|ERR|答7，忽略整副仅6张的首次上限。
36|OK|肌肉药水获得5、回合末失去5，完整对应C。
37|ERR|问饮用新增量却答2+5后的7，正确5。
38|ERR|仅复述药水新增5和回合末扣回规则，没有答当前力量4加5的9；数值题缺核心结果。
39|OK|火焰药水20伤害，完整对应A。
40|OK|火焰药水20正确。
41|ERR|答格挡总量14且用20−3=14，字段、输入与算术均不符实际伤害7。
42|ERR|只复述敏捷药水名称，未给效果或选项。
43|ERR|先说敏捷2，又明确说计算为敏捷4，核心字段自相矛盾，不计纯格式错。
44|ERR|答16并用4+12，药水实际加2应6。
45|ERR|串答敏捷药水，未给格挡药水12或正确A。
46|OK|格挡药水12正确。
47|ERR|答4且给9+2=4，正确21。
48|OK|力量药水获得2力量，完整对应D。
49|ERR|饮用新增力量先写3又写13，均非正确2且相互矛盾。
50|ERR|只给新增2力量，题目要求已有4饮用后的总量6；没有该总量。
51|ERR|酸液黏球4/A9为6是毛绒伏地虫错误D，正确甲虫C。
52|ERR|题问A8下限40，却答A9区间38—40，字段/进阶与结果都不符。
53|ERR|串答抽牌7、给3+2−5=7，正确是伤害6。
54|OK|完整给小啃兽顶撞/切割数值及正确进阶阈值，唯一对应D；额外哈气内容也正确，省略生命段不妨碍实体效果匹配。
55|ERR|问A8下限44，却答A9旧区间42—46。
56|ERR|串答手牌12且给13−2×1=12，正确伤害11。
57|ERR|答的是小啃兽顶撞/切割/哈气，属于错误D，正确毛绒伏地虫A。
58|ERR|没有给A8下限58，重复说A9下限并分别给55—57/58—59两个冲突区间。
59|ERR|串答手牌3且沿用基础4，正确A9伤害4。
60|ERR|答的是小啃兽顶撞/切割/哈气，属于错误D，正确乐加维林族母A。
61|ERR|A8下限应233，却给A9下限222。
62|ERR|串答手牌17，19+5−3也不等于17；正确伤害19。
63|ERR|答毛绒伏地虫酸液黏球，对应错误D，正确永世沙漏B。
64|ERR|A8生命应535，却答A9下限512。
65|ERR|串答手牌21且用22+5−2=21，正确伤害24。
66|ERR|串答抽牌7，未答没有弃牌应零次。
67|ERR|串答格挡13，未答本回合零张。
68|ERR|串答抽牌7，未答其他手牌两张。
69|ERR|只说力量扣回，未答伤害2。
70|OK|明确随机插入可在顶/中/底，等价A。
71|OK|明确升级剥夺生成灵魂+，直接回答生成时已升级A，升级13的附加数值正确。
72|ERR|仅复述升级愤怒的完整牌面效果，未就复制品本身给保持升级结论；不替模型补答问题。
73|ERR|串答错误角色/英文名称，没有前三张播放次数。
74|ERR|串答抽牌7且1+2=7，未答首次一层。
75|OK|明确回合末扣回这部分临时增加力量，唯一对应C。
76|ERR|复述训练20−6=14，忽略当前25格挡，应不掉血且剩5格挡。
77|OK|在十力量题设下明确20伤害，唯一对应D且无错误加算。
78|ERR|最终敏捷4且4+2=4，正确6。
79|ERR|串答抽牌7，未给格挡12。
80|ERR|答力量16并用4+12，正确6。
81|ERR|只复述愤怒+，未说选防御/正费优先，无法据此改成A。
82|ERR|串答抽牌7，没有回合结束免费失效结论。
83|ERR|声称无法打出并串答抽牌7，正确需要1能量。
84|OK|明确胜利生命76且70+6=76，唯一对应A。
85|ERR|声称第一张牌获得格挡，触发时点错误，应战斗开始。
86|ERR|仅重复问题金刚杵如何提供力量，没有答案。
87|ERR|只说背包影响抽2张，没有答第二回合仍5，亦未给首回合限定。
88|ERR|串答手牌7且虚构缩小可免费打出，未答持续。
89|ERR|声称固定40且给40−6=48，正确范围40—42。
90|ERR|串答力量药水获得2，没有回答小啃兽哈气每次增加2，不能仅因同数值改为C。
91|ERR|回答固定44—6，不是完整整数范围44—48。
92|ERR|回响形态/基础星7与力量增量无关，未回答第二次继续+7。
93|ERR|串答力量药水加2，未回答酸液伤害20。
94|ERR|串答抽牌7，没有第三次仍沉睡的行动结论。
95|ERR|只说这是干瘪之手，未回答两种唤醒分支。
96|ERR|随机选牌26、222−2=26，未给生命提高阈值A8。
97|ERR|答总力量7且4+2=7，题问第二次增量应5。
98|ERR|答力量提供10格挡，未给激光伤害38。
99|ERR|给55—57/512—58混乱范围，未给A8固定535。
100|ERR|循环复述question/选择/A/B直至1024新token上限截断，无有效伤害或正确C；截断作为伴随故障单列。
101|ERR|答7并给9+2−3=7，正确按倍率一次取整得10。
102|ERR|声称失去生命7且10+2−3=7，正确无生命损失、余2格挡。
103|ERR|答7且3+2=7，正确13。
104|ERR|答格挡7而非下回合力量3，且3+2=7算错。
105|ERR|答8且1+2=8，正确回响2层。
106|ERR|串答抽牌7且2+2=7，未答2/2/1。
107|ERR|串答手牌17，未答2/1/1。
"""
CODE_LORA_REVIEW = """
1|OK|明确选B。
2|ERR|把未升级基础9/弃牌4答成升级11/5。
3|OK|升级11/5正确。
4|ERR|复述训练基础版两弃牌17，题干升级一弃牌应16。
5|OK|每张其他手牌减2唯一对应A，省略基础伤害不改变该核心机制匹配。
6|OK|未升级13、其他手牌减2正确。
7|OK|升级16、其他牌减2正确。
8|ERR|答16且13+2×1不等于16；题干应16−2×3=10。
9|ERR|明确选C，正确B，不替模型重映射选项。
10|OK|未升级10正确。
11|OK|升级13正确。
12|ERR|答13且10+2−4=13算错；应升级13+2−4=11。
13|ERR|明确选B，正确C。
14|OK|未升级6正确。
15|OK|升级8正确。
16|ERR|答6且用8−2，未按力量1/格挡4算5。
17|ERR|明确选A，正确D。
18|OK|基础获得1层正确。
19|OK|基础费用3正确。
20|ERR|总伤害答8，漏回响追加一次；应升级愤怒两次各8共16。
21|OK|明确选B。
22|ERR|答当前全部手牌，正确有优先候选池D。
23|OK|明确唯一手牌立即免费，等价能耗0。
24|ERR|明确选C，正确A。
25|OK|胜利回复6正确。
26|ERR|答79且用回复1，正确到最大生命80。
27|ERR|答战斗开始额外抽2，对应错误C，正确锚10格挡D。
28|OK|开局格挡10正确。
29|ERR|答28且将防御8重复计算两次，题设只有一张，正确18。
30|ERR|明确选B，正确D。
31|OK|开局力量1正确。
32|ERR|沿用金刚杵加力量药水1+2=3，本题肌肉药水应1+5=6。
33|ERR|明确选C，正确B。
34|OK|首回合额外抽2正确。
35|ERR|答7，忽略整副只有6张。
36|OK|明确选C。
37|OK|肌肉药水5正确。
38|ERR|把肌肉药水加5换成2，答6而非9。
39|ERR|明确选C，正确A。
40|OK|火焰药水20正确。
41|ERR|答20且23−2×1不等于20；应20−13=7。
42|OK|选C且补充敏捷药水+2，无矛盾。
43|OK|敏捷药水2正确。
44|OK|明确饮用后6且4+2=6。
45|OK|明确选A。
46|ERR|格挡药水写24，正确12。
47|ERR|把新增12写7，答16，正确21。
48|ERR|明确选C，正确D。
49|OK|力量药水新增2正确。
50|OK|饮用后6且4+2=6正确。
51|ERR|明确选A，正确C。
52|ERR|A8甲虫生命下限36错，应40。
53|ERR|虽终值6正确，仍用A0基础7且7+3−5不等于6，不能当纯格式错。
54|ERR|明确选C，正确D。
55|ERR|小啃兽A8下限应44，却给38—40区间。
56|ERR|虽终值11正确，A9错误用基础12且12+3−5不等于11；应基础13。
57|ERR|明确选D，正确A。
58|ERR|问A8下限58却给55—57旧区间。
59|ERR|终值3错，用旧基础4且4+2−5不等于3；正确6+3−5=4。
60|OK|明确选A。
61|ERR|A8生命应233，却写222。
62|ERR|答18且用旧基础19，19+3−5也不等于18；正确19净伤。
63|ERR|明确选C，正确B。
64|ERR|A8生命应535，却写512。
65|ERR|答21且用旧基础22，22+3−5也不等于21；正确24。
66|ERR|反复说空牌/空牌堆，未答零次且虚构牌堆。
67|ERR|答弃牌13且9+4×2不等于13；本回合应零张。
68|ERR|答一张，正确两张其他手牌。
69|ERR|答16且13+2+5不等于16，正确保留负值后2。
70|OK|随机插入顶/中/底，完整对应A。
71|OK|明确生成灵魂已经升级A；首句免费可就近指代生成的0费灵魂，没有明确声称剥夺0费。
72|ERR|虽明确复制牌保持升级，却另声称本回合立即打出并升级；愤怒不因打出而升级，附加升级时机/效果错误，不算纯格式错。
73|ERR|三张各两次错误，第三张应一次。
74|OK|首次获得1层，唯一对应C。
75|ERR|明确把总力量恢复饮用前，错误A；正确只扣临时增量C。
76|ERR|声称掉20生命，附式20−5=15也与结论不符；正确不掉血、余5格挡。
77|ERR|前句20虽正确，后句声称力量直接加伤害，明确与不受力量机制冲突。
78|OK|敏捷6且4+2=6正确。
79|OK|明确12格挡并忽略敏捷/脆弱，完整对应A。
80|OK|力量6且4+2=6正确。
81|ERR|声称实际打出愤怒+且设唯一候选免费，未选正费防御并混淆遗物触发与出牌。
82|ERR|只提仍经过全局修正，未回答回合结束免费失效。
83|ERR|声称两修正不能共存而无法打出，正确需1能量。
84|OK|明确胜利回复6，题干70/80下唯一对应A到76。
85|ERR|写每回合开始获得格挡，正确仅战斗开始。
86|OK|明确每场战斗开始+1力量，完整对应A。
87|ERR|第二回合答7，背包只首回合多抽，应5。
88|OK|缩小不随回合递减，完整对应A。
89|ERR|把A8范围写38—40、把提升推迟到A9；正确A8已40—42，loose true是误判。
90|OK|完整JSON选C，strict和语义均正确；保留为correct，不计入a/b/c/d错误。
91|OK|明确A8起44—48完整范围，唯一对应C；附带低进阶42—46也正确。
92|ERR|第二次只+1错，正确继续+7。
93|ERR|答24且4+2×14不等于24，正确6+14=20。
94|ERR|第三次立刻斩击错，正确仍睡。
95|OK|完全格挡继续睡、受1伤眩晕后斩击，完整对应D。
96|ERR|把初始生命说成进阶8—9之间随机，未答A8阈值/固定233。
97|ERR|第二次增加13力量错，正确5。
98|ERR|正文目标生命31与公式宣称38矛盾，20+7×2实际34；题应2×(12+7)=38。
99|ERR|低进阶生命写535、高进阶557，均不符512/535。
100|ERR|终值13虽正确，明确6+3=13的等式错误且遗漏易伤乘区，不能当纯格式错。
101|ERR|答13且9+2×1不等于13，正确合并倍率一次取整得10。
102|ERR|答掉2生命、格挡耗尽，对应错误A；正确不掉血、余2格挡C。
103|OK|力量13且3+10=13，两瓶临时各5，完整对应C。
104|ERR|下回合5错，扣回两瓶临时量后应3。
105|OK|当前2层且1+1=2，完整对应C。
106|ERR|答2/1/1，漏两层回响覆盖第二张，正确2/2/1。
107|OK|新回合2/1/1，完整对应D。
"""
REVIEWS = {
    "lora_entity_lr2e-4": CODE_LORA_REVIEW,
    "full_qa_lr1e-5": FULL_REVIEW,
    "lora_qa_lr2e-4": LORA_REVIEW,
    "full_qa_lr5e-5": FULL_HIGH_LR_REVIEW,
}


def parse_reviews(text: str) -> dict[int, tuple[bool, str]]:
    result = {}
    for line in text.strip().splitlines():
        if not line.strip():
            continue
        index, verdict, reason = line.split("|", 2)
        number = int(index)
        if number in result or verdict not in {"OK", "ERR"} or not reason:
            raise ValueError("逐题复核记录重复或无明确判定")
        result[number] = verdict == "OK", reason
    if set(result) != set(range(1, 108)):
        raise ValueError("必须逐题复核全部107题，不能只审查loose错误子集")
    return result


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    count = Counter(row["attribution"] for row in rows)
    return {
        "total": len(rows),
        "strict_correct": sum(row["strict_correct"] for row in rows),
        "strict_error_total": sum(not row["strict_correct"] for row in rows),
        "truncated": sum(row["truncated"] for row in rows),
        "incomplete_finish": sum(row["incomplete_finish"] for row in rows),
        "loose_correct_before_review": sum(row["loose_correct"] for row in rows),
        "semantic_correct_after_review": sum(row["semantic_correct"] for row in rows),
        "semantic_wrong_after_review": sum(not row["semantic_correct"] for row in rows),
        "semantic_correct_without_ambiguous_extra": sum(
            row["semantic_correct"] and not row["extra_claim_ambiguity"] for row in rows
        ),
        "ambiguous_extra_claim_count": sum(
            row["extra_claim_ambiguity"] for row in rows
        ),
        "counts": {label: count[label] for label in ("a", "b", "c", "d")},
        "grader_false_negative": sum(row["grader_false_negative"] for row in rows),
        "grader_false_positive": sum(row["grader_false_positive"] for row in rows),
    }


def analyze_run(run_name: str, root: Path = ROOT) -> dict[str, Any]:
    run_dir = root / run_name / snapshot_for(run_name)
    hashes = {
        name: hashlib.sha256((run_dir / name).read_bytes()).hexdigest()
        for name in HASHES[run_name]
    }
    if hashes != HASHES[run_name]:
        raise ValueError("原始快照发生改变，不得静默复用旧语义审查")
    predictions = load_rows(run_dir / "predictions.jsonl")
    graded = load_rows(run_dir / "summary.graded.jsonl")
    source_summary = json.loads((run_dir / "summary.json").read_text())
    source_coverage = root / "audit" / "coverage.json"
    coverage = json.loads(source_coverage.read_text())
    questions = coverage["questions"]
    if len(questions) != 107:
        raise ValueError("归因底表必须为107题，主曲线99、公用引擎8")
    exam = [row for row in graded if row["set_name"] == "exam"]
    raw_exam = [row for row in predictions if row["set_name"] == "exam"]
    if len(exam) != 107 or len(raw_exam) != 107 or len(predictions) != 305:
        raise ValueError("快照记录数不完整")
    reviews = parse_reviews(REVIEWS[run_name])
    rows = []
    for index, (original, raw, fact) in enumerate(
        zip(exam, raw_exam, questions, strict=True), 1
    ):
        if original["id"] != raw["id"] or original["id"] != fact["question_id"]:
            raise ValueError("逐题复核顺序未与冻结107题对齐")
        if original["content"] != raw["content"]:
            raise ValueError("评分文件内容与原始预测不同")
        if raw["raw_content"].removesuffix("<|im_end|>") != raw["content"]:
            raise ValueError("raw_content除EOS外仍有其他内容，必须连同原文重新语义审查")
        if (
            original["item"]["question"] != fact["question"]
            or original["item"].get("choices") != fact["choices"]
        ):
            raise ValueError("题干或选项与事实底表不同")
        if original["item"]["answer"] != fact["answer"]:
            raise ValueError("标准答案与底表不一致")
        semantic_correct, review_reason = reviews[index]
        strict_correct = bool(original["strict"]["correct"])
        loose_correct = bool(original["loose"]["correct"])
        if strict_correct and not semantic_correct:
            raise ValueError("strict正确却存在语义错误，需单列strict误判审查")
        attribution = (
            "correct"
            if strict_correct
            else "d"
            if semantic_correct
            else fact["coverage"]
        )
        row = {
            "question_id": fact["question_id"],
            "entity_id": fact["entity_id"],
            "scope": fact["scope"],
            "question": fact["question"],
            "choices": fact["choices"],
            "answer": fact["answer"],
            "correct_option_text": fact["choices"][fact["answer"]]
            if fact["choices"]
            else None,
            "content": raw["content"],
            "raw_content": raw["raw_content"],
            "finish_reason": raw["finish_reason"],
            "truncated": original["truncated"],
            "incomplete_finish": original["incomplete_finish"],
            "strict_correct": strict_correct,
            "strict": original["strict"],
            "loose_correct": loose_correct,
            "loose": original["loose"],
            "semantic_correct": semantic_correct,
            "semantic_review_reason": review_reason,
            "attribution": attribution,
            "original_grader_attribution": original["attribution"],
            "coverage": fact["coverage"],
            "grader_false_negative": semantic_correct and not loose_correct,
            "grader_false_positive": loose_correct and not semantic_correct,
            "needed_facts": fact["needed_facts"],
            "missing_fact": fact["missing_fact"],
            "qa_missing_fact": fact["qa_missing_fact"],
            "evidence_qa_ids": fact["evidence_qa_ids"],
            "evidence_doc_ids": fact["evidence_doc_ids"],
            "evidence_qa": fact["evidence_qa"],
            "evidence_docs": fact["evidence_docs"],
            "coverage_rationale": fact["rationale"],
            "review_status": "explicit_all_107_response_semantic_review",
            "semantic_confidence": "core_clear_extra_ambiguous"
            if run_name == "full_qa_lr1e-5" and index == 71
            else "clear",
            "extra_claim_ambiguity": run_name == "full_qa_lr1e-5" and index == 71,
        }
        rows.append(row)
    summary = summarize(rows)
    by_scope = {
        scope: summarize([row for row in rows if row["scope"] == scope])
        for scope in ("trained_entity", "public_engine")
    }
    examples = {}
    for label in "abcd":
        candidates = [row for row in rows if row["attribution"] == label]
        if label == "d":
            # 按用户要求优先展示strict false、loose true且语义复核无冲突的D例子。
            candidates.sort(
                key=lambda row: (not row["loose_correct"], row["extra_claim_ambiguity"])
            )
        examples[label] = {
            "requested": 2,
            "available": len(candidates),
            "examples": candidates[:2],
        }
    training = source_summary["snapshots"][0]["sets"]["training_qa"]["all"]
    return {
        "metadata": {
            "run": run_name,
            "epoch": 30,
            "global_step": exam[0]["global_step"],
            "snapshot": str(run_dir),
            "training_files": ["qa.jsonl", "entity_documents.jsonl"]
            if run_name == "lora_entity_lr2e-4"
            else ["qa.jsonl"],
            "training_qa_count": 198,
            "entity_documents_in_training": run_name == "lora_entity_lr2e-4",
            "engine_documents_in_training": False,
            "attribution_total": 107,
            "learning_curve_total": 99,
            "public_engine_total": 8,
            "source_sha256": hashes,
            "coverage_sha256": hashlib.sha256(source_coverage.read_bytes()).hexdigest(),
            "raw_content_check": "全部107题raw_content去除末尾EOS后与content完全相同，无被清洗掉的额外回答；截断及未完成生成数单列。",
            "method": "该运行全部107条逐题复核；验证全部宽松true及false，按显式审查记录覆写内容正误，不修改原始评分",
            "reviewer": "审计助手逐条语义复核；未声称经过人类复审",
            "priority": "内容正确且strict false先归d，不受原coverage a/b/c限制；内容错误再按覆盖a/b/c归因",
            "semantic_policy": "允许不复述完整选项、不给字母但核心内容唯一对应正确项；禁止把复述实体名、漏答核心问题、错误结论或明确冲突推导算正确",
            "wrong_derivation_policy": "数值/字母碰巧正确但解释明确错用条件、算术不成立或引入替代输入，不计纯格式错误；相应loose true登记grader_false_positive",
            "ambiguity_policy": "Full第71题生成灵魂+核心状态明确，附加句指代不清单列标记；没有明确把13伤害归给灵魂或把剥夺称0费，按核心语义映射为d",
            "class_definitions": {
                "a": "内容错，QA加实体文档仍缺所需规则",
                "b": "内容错，所需规则在实体代码文档而QA缺失；是否实际入训见entity_documents_in_training，code运行已包含这些规则",
                "c": "内容错，实际训练QA已有事实或应用所需基础规则",
                "d": "内容正确但strict错误，包含原loose漏判的正确释义",
            },
            "scope_note": "复核107；主曲线99训练实体，引擎8另列；strict正确题保留correct、不计a/b/c/d错误；本报告保留strict/loose原结果，仅新增语义审查层",
        },
        "summary": summary,
        "by_scope": by_scope,
        "training_qa_reference": {
            key: training[key]
            for key in ("reference_exact_match", "key_values_and_names")
        },
        "examples_by_class": examples,
        "grader_false_negative_examples": [
            row for row in rows if row["grader_false_negative"]
        ][:2],
        "grader_false_positive_examples": [
            row for row in rows if row["grader_false_positive"]
        ][:2],
        "grader_false_negative_ids": [
            row["question_id"] for row in rows if row["grader_false_negative"]
        ],
        "grader_false_positive_ids": [
            row["question_id"] for row in rows if row["grader_false_positive"]
        ],
        "questions": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--run", choices=list(REVIEWS), action="append")
    args = parser.parse_args()
    summaries = []
    for run_name in args.run or REVIEWS:
        result = analyze_run(run_name, args.root)
        output = args.root / "audit" / f"errors30_{run_name}.json"
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        summaries.append(
            {
                "run": run_name,
                "output": str(output),
                "metadata": result["metadata"],
                "summary": result["summary"],
                "by_scope": result["by_scope"],
            }
        )
        print(
            json.dumps(
                {
                    "run": run_name,
                    "output": str(output),
                    **result["summary"],
                    "by_scope": result["by_scope"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    summary_path = args.root / "audit" / "errors30_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "scope": "仅完成30轮的主运行；高LR LoRA5e-4早停对照不纳入30轮归因",
                "runs": summaries,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
