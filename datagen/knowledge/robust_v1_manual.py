"""robust_v1 逐题手写的题面：首领／精英、机制推断、公告机制、疯狂科学、游戏结构、搭配类题。

每条：(主题库 id, 问法风格, 作答形式, 新题面[, 选项])。题面按原题事实逐题改写，答案沿用主题库金标；
作答形式缩写：
- ``unit:X`` 数值带单位；``bracket`` 【】括注；``reason`` 先理由后结论；``json:键`` 自定义键 JSON；
  ``fill`` 填空（题面里自带横线）；``num_en`` 英文题只答数字；
- ``c5n`` 原四个选项＋“以上都不对”（不是答案）；``c3n`` 金标＋1 个干扰＋“以上都不对”；
  ``c3na`` 2 个干扰＋“以上都不对”（答案）；``c3`` 金标＋2 个干扰；
- ``yn:是/否`` 是非题的作答词（``neg`` 选项为真时金标取反，用于否定式改写）；``yn_en`` 用英文 yes/no；
- ``kv`` 逐行“名称：数值”，``names`` 给出新名称（按原金标键的顺序）；``jsonm`` 多键 JSON，``keys`` 给出新键；
- ``short`` 短答，``accepted`` 给出可接受写法，``space`` 给出闭集。
"""

from __future__ import annotations

import re
from typing import Any

from datagen.knowledge import robust_v1_core as B
from datagen.knowledge import robust_v1_text as T
from datagen.knowledge import terminology as TM

Record = dict[str, Any]
BOSS = "exam/merged_v5_boss/"

# ---------------------------------------------------------------- 首领与精英（152）

BOSS_ITEMS: list[tuple[Any, ...]] = [
    (
        "LAGAVULIN_MATRIARCH_BOSS/siphon_defend/0",
        "dialogue",
        "unit:点",
        "族母已经对我用过两次灵魂汲取了，我本来一点敏捷都没有。现在打一张牌面5点格挡的防御，实际能拿到多少格挡？",
    ),
    (
        "LAGAVULIN_MATRIARCH_BOSS/siphon_owner/1",
        "reverse",
        "c5n",
        "有个招式叫「灵魂汲取」，会让你掉力量和敏捷。用这一招的是哪个敌人？",
    ),
    (
        "LAGAVULIN_MATRIARCH_BOSS/bludgeon_wake/10/2",
        "dialogue",
        "yn:会/不会",
        "A10，第一回合族母还在睡（233血、12格挡），我一张升级重锤砸了42点上去。接下来这个敌人回合她会出手攻击我吗？",
    ),
    (
        "LAGAVULIN_MATRIARCH_BOSS/slash2/10/3",
        "colloquial",
        "unit:点",
        "进阶10的乐加维林族母，招式 Slash2 会给她自己加几点格挡？",
    ),
    (
        "LAGAVULIN_MATRIARCH_BOSS/app/wake/10/1/4",
        "negation",
        "yn:对/不对",
        "A10第一回合，乐加维林族母正睡着，身上12点格挡。我只打了一张6点的打击。有人说“这一下就能把她打醒”，对吗？",
    ),
    (
        "LAGAVULIN_MATRIARCH_BOSS/hand/poison_card/0/3/6",
        "dialogue",
        "reason",
        "进阶0，族母一直在睡，身上11点格挡。我到第3回合才打出一张致命毒药（5层中毒），之后每回合只按结束。她从第几个回合起开始攻击？",
    ),
    (
        "LAGAVULIN_MATRIARCH_BOSS/hand/siphon_turn/0/2/7",
        "dialogue",
        "kv",
        "进阶0，族母已经用了两次灵魂汲取，我现在力量-4、敏捷-4。这回合我打3张升级防御、2张升级打击，她下一招是基础19点的攻击。我总共能叠多少格挡？每张打击实际打多少？最后我掉几点血？",
        {"names": ["总格挡", "单张打击", "失去生命"]},
    ),
    (
        "LAGAVULIN_MATRIARCH_BOSS/hand/siphon_turn/10/2/9",
        "comparison",
        "jsonm",
        "A10的族母已经汲取过两次（我力量-4、敏捷-4）。我出了3张升级防御和2张升级打击，她马上要打一个基础21点的攻击。请算出：我的总格挡、每张打击的伤害、我最终丢掉的生命。",
        {"keys": ["block_total", "per_strike", "hp_lost"]},
    ),
    (
        "LAGAVULIN_MATRIARCH_BOSS/hand/funnel/10/1/8",
        "distractor",
        "bracket",
        "我这把玩的是静默猎手，带着扭曲漏斗（开战时给所有敌人4层中毒）。顺便一提，我前面已经清了三个问号房。进阶10遇到乐加维林族母，我每回合都只按结束回合，她第一次攻击我是在第几个敌人回合？",
    ),
    (
        "SOUL_FYSH_BOSS/beckon_cost/0",
        "colloquial",
        "fill",
        "填空：灵魂异鱼塞给我的呼唤，打出去要花____点能量。",
    ),
    (
        "SOUL_FYSH_BOSS/fade_hit/1",
        "dialogue",
        "unit:点",
        "灵魂异鱼上回合刚用了消逝，这回合我砸一张42点的重锤过去，它实际掉几点血？",
    ),
    (
        "SOUL_FYSH_BOSS/app/beckon/0/1/15/2",
        "colloquial",
        "bracket",
        "进阶0打灵魂异鱼，回合结束时我手里还捏着1张呼唤，身上有15点格挡。这张呼唤会让我掉几点生命？",
    ),
    (
        "SOUL_FYSH_BOSS/hand/intangible/0/TWIN_STRIKE/6",
        "dialogue",
        "unit:点",
        "进阶0，灵魂异鱼刚放完消逝。我这回合连着打出3张双重打击（每张5点打两下），它总共掉多少血？",
    ),
    (
        "SOUL_FYSH_BOSS/hand/intangible/10/TWIN_STRIKE/8",
        "en_q_zh_a",
        "num_en",
        "Ascension 10: Soul Fysh has just used Fade. This turn I play three Twin Strikes (5 damage, two hits each) on it. How much HP does it lose in total?",
    ),
    (
        "SOUL_FYSH_BOSS/hand/beckon/0/3/10/7",
        "dialogue",
        "reason",
        "进阶0，我回合结束时手里还剩3张呼唤，身上10点格挡；灵魂异鱼这回合要打我13点。这一轮（我的回合结束加它的回合）我一共掉多少血？",
    ),
    (
        "SOUL_FYSH_BOSS/hand/beckon/10/3/10/9",
        "distractor",
        "unit:点",
        "我用手柄玩，刚才手滑没把呼唤打掉。A10，我按下结束回合时还攥着3张呼唤，格挡是10；灵魂异鱼接下来要打我15点。从我结束回合到它行动完，我总共损失多少生命？",
    ),
    (
        "WATERFALL_GIANT_BOSS/explode/0/8/0",
        "colloquial",
        "json:dmg",
        "进阶0，第8个回合我把瀑布巨兽打空了血。它随后的爆炸会打我多少（不算格挡和别的修正）？",
    ),
    (
        "WATERFALL_GIANT_BOSS/weak/10/7",
        "dialogue",
        "unit:点",
        "A10，瀑布巨兽“即将爆发”记下来的爆炸是35点。我给它上了虚弱，爆炸实际打多少？",
    ),
    (
        "WATERFALL_GIANT_BOSS/block/8",
        "negation",
        "c3n",
        "瀑布巨兽爆炸的那一下，格挡还管用吗？",
    ),
    (
        "WATERFALL_GIANT_BOSS/gun3/0/9",
        "colloquial",
        "unit:点",
        "进阶0的瀑布巨兽在力量不变的情况下，第三次放压力炮能打多少伤害？",
    ),
    (
        "WATERFALL_GIANT_BOSS/app/blk/0/13/10",
        "dialogue",
        "reason",
        "进阶0，第13回合瀑布巨兽被我打空血，进入即将爆发。紧接着我的回合里我叠了15点格挡。爆炸让我掉几点血？",
    ),
    (
        "WATERFALL_GIANT_BOSS/app/weak/10/8/15",
        "colloquial",
        "bracket",
        "A10，第8回合打空瀑布巨兽后它开始即将爆发，我随后给它灌了一瓶虚弱药水。我没有格挡，爆炸伤害是多少？",
    ),
    (
        "WATERFALL_GIANT_BOSS/hand/delay/0/9/10/18",
        "comparison",
        "kv",
        "进阶0打瀑布巨兽：我第9回合就能把它打空，也可以拖到第10回合再动手。两种做法下，之后的爆炸分别打我多少？",
        {"names": ["第9回合打空", "第10回合打空"]},
    ),
    (
        "WATERFALL_GIANT_BOSS/hand/delay/0/12/13/19",
        "comparison",
        "jsonm",
        "进阶0，瀑布巨兽我第12回合能打空，也可以再拖一回合到第13回合。比较一下两种时机的爆炸伤害。",
        {"keys": ["turn12", "turn13"]},
    ),
    (
        "WATERFALL_GIANT_BOSS/hand/delay/10/9/10/20",
        "comparison",
        "kv",
        "A10的瀑布巨兽：第9回合打空它，或者拖到第10回合再打空，爆炸各会打我几点？",
        {"names": ["第9回合", "第10回合"]},
    ),
    (
        "WATERFALL_GIANT_BOSS/hand/delay/10/12/13/21",
        "comparison",
        "jsonm",
        "进阶10，我能在第12回合或第13回合把瀑布巨兽打空。两种情况下随后的爆炸各是多少？",
        {"keys": ["早一回合", "晚一回合"]},
    ),
    (
        "CEREMONIAL_BEAST_BOSS/trig/10/0",
        "dialogue",
        "c5n",
        "A10，仪式兽178血，身上「横冲直撞」能力160层、力量2。我一张升级重锤打出42点。之后它会怎样，下个敌人回合做什么？",
    ),
    (
        "CEREMONIAL_BEAST_BOSS/notrig/10/1",
        "negation",
        "yn:对/不对",
        "进阶10，仪式兽220血，「横冲直撞」能力160层。这回合我只打掉42点。朋友说“这样它的能力就触发了”，他说得对吗？",
    ),
    (
        "CEREMONIAL_BEAST_BOSS/plow_effect/10/2",
        "colloquial",
        "c3n",
        "进阶10，仪式兽身上那个160层的「横冲直撞」能力是干什么用的？",
    ),
    (
        "CEREMONIAL_BEAST_BOSS/plow_dmg/10/3",
        "colloquial",
        "unit:点",
        "A10，仪式兽的能力一直没被触发，我也没格挡。它第三次使出招式「横冲直撞」打我多少？",
    ),
    (
        "CEREMONIAL_BEAST_BOSS/ringing2/4",
        "dialogue",
        "yn:还会/不会了",
        "仪式兽用野兽咆哮给我上了昏眩。到我下下个回合，这个昏眩还会限制我出牌吗？",
    ),
    (
        "CEREMONIAL_BEAST_BOSS/crush/10/5",
        "colloquial",
        "bracket",
        "进阶10，仪式兽被击晕之后，第二次使用碾碎，结算完它有几点力量？",
    ),
    (
        "CEREMONIAL_BEAST_BOSS/app/plow/0/210/168/6",
        "dialogue",
        "yn:会/不会",
        "进阶0，仪式兽现在210血，「横冲直撞」能力150层、力量0。我打一张升级重锤（42点），它的「横冲直撞」能力会被触发吗？",
    ),
    (
        "CEREMONIAL_BEAST_BOSS/hand/strip/0/2/13",
        "dialogue",
        "kv",
        "进阶0，仪式兽已经用过3次招式「横冲直撞」，现在6点力量、168血。这回合我把它打到150以下。随后两个敌人回合它分别打我多少？它的力量会变成几？",
        {"names": ["下一个敌人回合", "再下一个敌人回合", "它的力量"]},
    ),
    (
        "CEREMONIAL_BEAST_BOSS/hand/strip/10/2/14",
        "colloquial",
        "jsonm",
        "A10，仪式兽已经第3次用过招式「横冲直撞」，力量6、生命178。我这回合把它压到160以下。之后连续两个敌人回合它对我造成的伤害、以及它的力量各是多少？",
        {"keys": ["enemy_turn_1", "enemy_turn_2", "strength"]},
    ),
    (
        "CEREMONIAL_BEAST_BOSS/hand/ringing/10/15",
        "dialogue",
        "unit:张",
        f"A10，仪式兽的野兽咆哮让我昏眩了。我手里全是0费的{TM.card_name('ANGER')}，能量也充足。这回合我最多能打出几张？",
    ),
    (
        "THE_KIN_BOSS/kill_priest_choice/0",
        "colloquial",
        "c3na",
        "打同族小队时，同族神官一死，当场会发生什么？",
    ),
    (
        "THE_KIN_BOSS/orb_weak/1",
        "colloquial",
        "fill",
        "填空：同族神官的虚弱法球会给我上____层虚弱。",
    ),
    (
        "THE_KIN_BOSS/kill_follower/10/2",
        "dialogue",
        "c5n",
        "进阶10，我第一回合就干掉了一个同族信徒。剩下那个信徒第二次出手用的是什么招？",
    ),
    (
        "THE_KIN_BOSS/dance/10/3",
        "colloquial",
        "unit:点",
        "A10的同族信徒跳一次力量之舞，能加几点力量？",
    ),
    (
        "THE_KIN_BOSS/app/priest_str/0/4/4",
        "dialogue",
        "unit:点",
        "进阶0打同族小队，我开战后每回合都只按结束。第4个敌人回合打完以后，同族神官身上有几点力量？",
    ),
    (
        "THE_KIN_BOSS/app/fol_str/0/1/5",
        "colloquial",
        "kv",
        "进阶0，同族小队开打，我一直只结束回合。第1个敌人回合结束时，两名同族信徒（左边那个和右边那个）各有几点力量？",
        {"names": ["左", "右"]},
    ),
    (
        "THE_KIN_BOSS/hand/stack/0/7/10",
        "dialogue",
        "reason",
        "进阶0，对同族小队我一直不出手。到第7个敌人回合，他们三个加起来打我多少？",
    ),
    (
        "THE_KIN_BOSS/hand/stack/10/7/12",
        "colloquial",
        "bracket",
        "A10的同族小队，我从头到尾不动手。第7个敌人回合三人合计对我造成多少伤害？",
    ),
    (
        "THE_KIN_BOSS/hand/weak/10/11",
        "dialogue",
        "unit:点",
        "A10，同族神官刚拿虚弱法球砸了我。这回合我用一张6点的打击去打神官，能打出几点伤害？",
    ),
    (
        "VANTOM_BOSS/slip_two/10/0",
        "dialogue",
        "unit:点",
        "A10，墨影幻灵的滑溜只剩2层了。我接连出了两张双重打击，每张都是两下各5点。它总共会少多少生命？",
    ),
    (
        "VANTOM_BOSS/bludgeon/10/1",
        "colloquial",
        "unit:点",
        "进阶10刚开局，我对墨影幻灵砸了一张升级重锤（42点），它实际少几点血？",
    ),
    (
        "VANTOM_BOSS/multi/2",
        "colloquial",
        "c3n",
        "墨影幻灵有5层滑溜的时候，我拿一张打三段的攻击牌打它，会是什么结果？",
    ),
    (
        "VANTOM_BOSS/wound_exhaust/3",
        "zh_q_en_a",
        "yn_en",
        "墨影幻灵塞进我牌里的伤口，可以被燃烧契约选中然后消耗掉吗？",
    ),
    (
        "VANTOM_BOSS/app/slip/0/4/STRIKE_IRONCLAD/4",
        "colloquial",
        "fill",
        "填空：进阶0，墨影幻灵还有4层滑溜时，我打它一张6点的打击，它失去____点生命。",
    ),
    (
        "VANTOM_BOSS/hand/slip/0/BLUDGEON/7",
        "dialogue",
        "kv",
        "进阶0，开局时墨影幻灵有8层滑溜。我第一回合打出一张升级重锤（42点）。它掉了多少血？滑溜还剩几层？",
        {"names": ["掉血量", "剩余层数"]},
    ),
    (
        "VANTOM_BOSS/hand/slip/10/BLUDGEON/9",
        "colloquial",
        "jsonm",
        "A10开局，墨影幻灵带着9层滑溜，我第一回合用升级重锤（42点）打它。请给出它失去的生命和剩下的滑溜层数。",
        {"keys": ["hp_loss", "slippery_left"]},
    ),
    (
        "VANTOM_BOSS/hand/poison/0/2/8",
        "dialogue",
        "kv",
        "进阶0，开局我对墨影幻灵打了两张致命毒药，总共10层中毒。到它回合开始、中毒结算完，它掉多少血？滑溜还剩几层？",
        {"names": ["中毒造成", "滑溜剩"]},
    ),
    (
        "VANTOM_BOSS/hand/poison/10/2/10",
        "colloquial",
        "jsonm",
        "进阶10开局，我给墨影幻灵上了10层中毒（两张致命毒药）。它回合开始中毒生效后，生命少了多少、滑溜还剩几层？",
        {"keys": ["生命减少", "剩余滑溜"]},
    ),
    (
        "THE_INSATIABLE_BOSS/sandpit/0/5/2/0",
        "dialogue",
        "bracket",
        "进阶0打无厌沙虫，沙坑现在是5。我这回合打出2张狂乱逃离然后结束回合。下一个敌人回合开始后，沙坑是多少？",
    ),
    (
        "THE_INSATIABLE_BOSS/drop/10/4",
        "dialogue",
        "reason",
        "A10，无厌沙虫的沙坑现在是4。我这回合没打出狂乱逃离（手里的太贵或者根本没抽到），之后也一直打不出来。从下一个敌人回合算第1个，我会在第几个敌人回合开始时被沙坑吞掉？",
    ),
    (
        "THE_INSATIABLE_BOSS/passive_death_x/5",
        "cloze",
        "fill",
        "填空：打无厌沙虫时如果一张狂乱逃离都不打、每回合只按结束，我会在第____个敌人回合开始时被沙坑弄死。",
    ),
    (
        "THE_INSATIABLE_BOSS/fe_cost_x/6",
        "colloquial",
        "unit:费",
        "狂乱逃离这张牌之前已经出过一回，现在再看它，打出去要花几点能量？",
    ),
    (
        "THE_INSATIABLE_BOSS/fe_hold_x/7",
        "negation",
        "c3n",
        "狂乱逃离到回合结束时还留在手里，会发生什么？",
    ),
    (
        "THE_INSATIABLE_BOSS/liquify_n/8",
        "colloquial",
        "unit:张",
        "无厌沙虫的液化地面会往我的牌堆里塞几张狂乱逃离？",
    ),
    (
        "THE_INSATIABLE_BOSS/app/cost/0/2/9",
        "dialogue",
        "kv",
        "进阶0，我打出一张当前耗能是2的狂乱逃离。这次花了几点能量？它进弃牌堆之后耗能变成几？",
        {"names": ["这次花了", "弃牌堆里的耗能"]},
    ),
    (
        "THE_INSATIABLE_BOSS/hand/budget/0/3/11",
        "dialogue",
        "reason",
        "进阶0对上无厌沙虫，第二回合起我的打法固定：每回合只有3点能量，只出狂乱逃离、而且总挑当时最便宜的那张，一回合至多3张，其他牌一张不碰。照这样，我会在第几个回合被沙坑吞掉？",
    ),
    (
        "THE_INSATIABLE_BOSS/hand/budget/10/3/13",
        "en_q_zh_a",
        "num_en",
        "Ascension 10 against The Insatiable: starting from turn 2, each turn I play up to three Frantic Escapes (always the cheapest one, with only 3 energy per turn and no other cards). On which turn does the sandpit swallow me?",
    ),
    (
        "THE_INSATIABLE_BOSS/hand/order/0/kill/2/12",
        "dialogue",
        "c3",
        "进阶0，液化地面之后，我从第二回合开始就一直保持无厌沙虫中毒。第八回合要结束时，沙坑剩1，它挂着57层中毒、剩49点血。我这回合没出狂乱逃离就按了结束。结局是？",
    ),
    (
        "THE_INSATIABLE_BOSS/hand/order/10/kill/2/15",
        "dialogue",
        "c3",
        "A10，从第2回合起我一直让无厌沙虫保持中毒。第9回合结束时沙坑剩1，它有56层中毒、12点血，我没打狂乱逃离就结束回合了。会怎样收场？",
    ),
    (
        "THE_INSATIABLE_BOSS/hand/race/10/1/14",
        "dialogue",
        "yn:能/不能",
        "A10，我每回合6点能量，牌组里全是升级重锤（42点），沙坑掉到3以下就打狂乱逃离续命。这样能把341血的无厌沙虫打死吗？",
    ),
    (
        "THE_INSATIABLE_BOSS/hand/order/10/short/2/16",
        "colloquial",
        "c3",
        "A10，液化地面放完以后，从第二回合起我持续给无厌沙虫叠毒。到第八回合收尾时，沙坑只剩1，它身上57层中毒、还有63点血，我直接结束回合。最后会怎样？",
    ),
    (
        "KNOWLEDGE_DEMON_BOSS/dis_two/0",
        "colloquial",
        "unit:层",
        "知识恶魔的前两次诅咒我都选了瓦解，现在我身上的瓦解有几层？",
    ),
    (
        "KNOWLEDGE_DEMON_BOSS/third_opt/1",
        "reverse",
        "c3n",
        "知识恶魔第三次给知识的诅咒时，除了瓦解，另一个可选项是什么？",
    ),
    (
        "KNOWLEDGE_DEMON_BOSS/wasteaway/2",
        "dialogue",
        "unit:点",
        "我在知识恶魔那里选了衰朽，没有任何别的能量效果。之后我每回合有几点能量？",
    ),
    (
        "KNOWLEDGE_DEMON_BOSS/ponder_heal/3",
        "colloquial",
        "bracket",
        "知识恶魔还剩273血时用了思考，回完血它是多少生命？",
    ),
    (
        "KNOWLEDGE_DEMON_BOSS/app/dis/0/4/4",
        "dialogue",
        "unit:层",
        "进阶0，三次知识的诅咒我按顺序选了瓦解、瓦解、衰朽。我身上的瓦解一共多少层？",
    ),
    (
        "KNOWLEDGE_DEMON_BOSS/app/curse/10/5/6",
        "colloquial",
        "kv",
        "A10，知识恶魔的三次诅咒我依次选了心灵腐化、瓦解、衰朽。在没有其他相关效果时，之后我每回合抽几张牌、有几点能量、回合结束受多少瓦解伤害？",
        {"names": ["每回合抽牌数", "每回合能量", "瓦解伤害值"]},
    ),
    (
        "KNOWLEDGE_DEMON_BOSS/hand/curse/0/5/16",
        "dialogue",
        "jsonm",
        "进阶0，知识恶魔三次诅咒我选的是心灵腐化、瓦解、衰朽。到了第10回合，我每回合几点能量、瓦解几层？这回合我只出了一张5格挡的防御，回合结束瓦解让我掉几点血？",
        {"keys": ["energy", "disintegration_stacks", "hp_lost"]},
    ),
    (
        "KNOWLEDGE_DEMON_BOSS/hand/curse/10/5/17",
        "colloquial",
        "kv",
        "A10，三次知识的诅咒依次选了心灵腐化、瓦解、衰朽。第10回合时：我每回合的能量、身上瓦解的层数，以及这回合只打一张5格挡防御时回合结束瓦解造成的掉血，分别是多少？",
        {"names": ["每回合能量", "身上瓦解", "回合结束掉血"]},
    ),
    (
        "KAISER_CRAB_BOSS/face_crusher/10/0",
        "dialogue",
        "unit:点",
        "A10打帝皇蟹，第1回合我用打击打了碾碎爪。火箭的瞄准十字（基础4点）会打我多少？",
    ),
    (
        "KAISER_CRAB_BOSS/rage/10/1",
        "colloquial",
        "bracket",
        "进阶10，碾碎爪已经有3点力量了，这时火箭被打死。碾碎爪的力量会变成几？",
    ),
    (
        "KAISER_CRAB_BOSS/turn/2",
        "reverse",
        "c3n",
        "打帝皇蟹时，我想让碾碎爪转到我面前、火箭转到我背后。该怎么操作？",
    ),
    (
        "KAISER_CRAB_BOSS/app/face/0/2/Crusher/3",
        "dialogue",
        "kv",
        "进阶0帝皇蟹战第2回合，我用打击打了碾碎爪然后结束回合。我没格挡。两只钳子分别打我多少？不攻击的写0。",
        {"names": ["碾碎爪", "火箭"]},
    ),
    (
        "KAISER_CRAB_BOSS/app/face/0/1/Rocket/5",
        "colloquial",
        "jsonm",
        "进阶0，帝皇蟹战第1回合我拿打击打了火箭，随后结束回合（零格挡）。碾碎爪和火箭各打我几点？没攻击记0。",
        {"keys": ["crusher", "rocket"]},
    ),
    (
        "KAISER_CRAB_BOSS/hand/rage/0/Crusher/9",
        "dialogue",
        "kv",
        "进阶0打帝皇蟹，我集火先打死了碾碎爪。这一刻另一只钳子的力量和格挡分别变成多少？",
        {"names": ["力量值", "格挡值"]},
    ),
    (
        "KAISER_CRAB_BOSS/hand/rage/10/Crusher/11",
        "colloquial",
        "jsonm",
        "A10帝皇蟹战，我先把碾碎爪打死了。剩下那只钳子当时的力量、格挡各是多少？",
        {"keys": ["strength", "block"]},
    ),
    (
        "KAISER_CRAB_BOSS/hand/facing/0/2/Rocket/0/10",
        "dialogue",
        "unit:点",
        "进阶0帝皇蟹战第2回合，我一张防御都没打，只用打击打了火箭（所以0格挡），然后结束回合。这个敌人回合我总共掉多少血？",
    ),
    (
        "KAISER_CRAB_BOSS/hand/facing/10/2/Rocket/0/12",
        "distractor",
        "reason",
        "我室友在旁边看我打帝皇蟹。A10第2回合，我没出防御，只拿打击打了火箭（格挡是0），就结束回合了。这一轮敌人行动下来我掉几点血？",
    ),
    (
        "AEONGLASS_BOSS/str/10/0",
        "colloquial",
        "unit:点",
        "进阶10，永世沙漏第二次用完加大力度后，它有几点力量？",
    ),
    (
        "AEONGLASS_BOSS/wither_ex/1",
        "zh_q_en_a",
        "yn_en",
        "永世沙漏塞给我的凋萎，能被燃烧契约消耗掉吗？",
    ),
    (
        "AEONGLASS_BOSS/app/presence/0/2/2",
        "cloze",
        "fill",
        "填空：进阶0打永世沙漏，我每回合只打2张牌，那么我会在第____个回合第一次因为凋萎存在而拿到凋萎。",
    ),
    (
        "AEONGLASS_BOSS/app/wither/0/2/1/3",
        "colloquial",
        "bracket",
        "进阶0，永世沙漏已经用过两次加大力度。我回合结束时手里有1张凋萎、没有格挡，总共要挨多少伤害？",
    ),
    (
        "AEONGLASS_BOSS/inter/WITHER/retain/10/9",
        "dialogue",
        "unit:点",
        "A10，我带着符文金字塔（回合结束不弃手牌），手里有两张凋萎。回合结束时它们一共让我受多少伤害？",
    ),
    (
        "AEONGLASS_BOSS/hand/wither_block/0/2/10",
        "dialogue",
        "unit:点",
        "进阶0，永世沙漏已经加大力度两次。回合结束时我手里1张凋萎，身上10点格挡。这张凋萎让我掉几点血？",
    ),
    (
        "AEONGLASS_BOSS/hand/fullhand/10/DEFEND_SILENT/11",
        "dialogue",
        "short",
        "A10打永世沙漏，这场我已经出过5张牌，现在手里正好10张。我再打出一张防御作为第6张，凋萎存在给的那张凋萎会去哪？",
        {
            "accepted": ["手牌", "手里", "手中", "进手牌"],
            "space": ["手牌", "弃牌堆", "抽牌堆", "消耗牌堆"],
        },
    ),
    (
        "QUEEN_BOSS/chains_app_x/0",
        "dialogue",
        "reason",
        "女王给我上了3层魂缚锁链。我这回合抽到5张0费牌，前3张带魂缚。我把能打的都打完以后，手里还剩几张魂缚牌？",
    ),
    (
        "QUEEN_BOSS/amalgam_dead/10/1",
        "colloquial",
        "c5n",
        "A10，火炬头聚合体被打死了。女王紧接着会用哪一招？",
    ),
    (
        "QUEEN_BOSS/queen_dead/2",
        "colloquial",
        "c3na",
        "如果我先把女王打死，火炬头聚合体会怎么样？",
    ),
    (
        "QUEEN_BOSS/app/after_amalgam/0/6/3",
        "dialogue",
        "c5n",
        "进阶0女王战，我从第6回合开始集火火炬头聚合体，打死它时女王0点力量。女王之后三个回合的招式按顺序是什么？",
    ),
    (
        "QUEEN_BOSS/hand/vuln_block/0/3/4",
        "dialogue",
        "unit:点",
        "进阶0女王战，女王的“你是我的了”已经用过。第三回合我手上只能出3张防御，格挡加起来9点；火炬头聚合体接着放光束。我少几点血？",
    ),
    (
        "QUEEN_BOSS/hand/kill/10/0/5",
        "dialogue",
        "bracket",
        "A10女王战，火炬头聚合体只剩32血了，但这回合我不打它。接下来的敌人回合我一共挨多少伤害？",
    ),
    (
        "TEST_SUBJECT_BOSS/claw/10/0",
        "colloquial",
        "unit:段",
        "A10难度，实验体在第二形态里第四回放出多次爪击，这一招连着打多少下？",
    ),
    (
        "TEST_SUBJECT_BOSS/growl/10/1",
        "colloquial",
        "unit:张",
        "A10的实验体到了第三形态，燃烧之吼会往我这塞几张灼伤？",
    ),
    (
        "TEST_SUBJECT_BOSS/hp/10/2",
        "colloquial",
        "unit:点",
        "A10难度下，实验体进入第二形态以后，它的最大生命有多少？",
    ),
    (
        "TEST_SUBJECT_BOSS/app/claw/0/4/3",
        "dialogue",
        "kv",
        "进阶0，实验体的第二形态已经是第四次放多次爪击了，我身上零格挡。这一招打我几下？我会多出几张伤口？",
        {"names": ["段数合计", "伤口"]},
    ),
    (
        "TEST_SUBJECT_BOSS/app/enrage/10/2/4",
        "dialogue",
        "unit:点",
        "A10，实验体第一形态。第1回合我打了2张防御就结束回合，它的噬咬（基础22点）打我多少？不用考虑格挡抵掉的部分。",
    ),
    (
        "TEST_SUBJECT_BOSS/hand/enrage_vuln/0/2/8",
        "dialogue",
        "kv",
        "进阶0，实验体（第一形态）上一招颅骨重击让我挂上了1层易伤，它下一招是基础20点的噬咬。我这回合靠2张防御攒了10点格挡，然后结束回合。噬咬最终打出多少？我真正少了几点血？",
        {"names": ["噬咬", "实际掉血"]},
    ),
    (
        "TEST_SUBJECT_BOSS/hand/enrage_vuln/10/2/11",
        "colloquial",
        "jsonm",
        "A10，实验体第一形态刚用颅骨重击给我挂了1层易伤，接下来是噬咬（基础22）。我这回合用2张防御叠了10点格挡后结束回合。噬咬的伤害和我实际损失的生命各是多少？",
        {"keys": ["bite", "lost"]},
    ),
    (
        "TEST_SUBJECT_BOSS/hand/stabs/0/3/0/9",
        "dialogue",
        "kv",
        "进阶0，实验体（第二形态）这是第三次放多次爪击，每一下10点，而我一点格挡都没有。会有几下真正伤到我？我会被塞几张伤口？",
        {"names": ["打穿段数", "伤口"]},
    ),
    (
        "TEST_SUBJECT_BOSS/hand/stabs/10/3/0/13",
        "colloquial",
        "jsonm",
        "A10，实验体第二形态第3次多次爪击（每段11点），我身上没有格挡。穿透格挡的段数、我得到的伤口张数各是多少？",
        {"keys": ["hits_through", "wounds"]},
    ),
    (
        "TEST_SUBJECT_BOSS/hand/nemesis_str/0/10",
        "comparison",
        "kv",
        "进阶0，实验体第三形态。我先喝力量药水（+2力量），再打一张双重打击。分别在它有无实体的回合、没有无实体的回合这么做，它各掉多少血？",
        {"names": ["有无实体", "没有无实体"]},
    ),
    (
        "TEST_SUBJECT_BOSS/hand/enrage_weak/10/1/12",
        "dialogue",
        "reason",
        "A10，实验体第一形态，第1回合我打出2张防御（共10点格挡），还给它喝了虚弱药水。它的噬咬（基础22）打我多少？",
    ),
    (
        "TEST_SUBJECT_BOSS/hand/nemesis/10/TWIN_STRIKE/14",
        "comparison",
        "jsonm",
        "进阶10，实验体第三形态。我手里一张双重打击（5点×2）。如果在它有无实体的回合打出、或者在它没有无实体的回合打出，它分别掉多少血？",
        {"keys": ["intangible", "normal"]},
    ),
    (
        "TEST_SUBJECT_BOSS/hand/untarget/10/15",
        "dialogue",
        "set",
        f"A10，实验体第一形态刚被我一张升级重锤打倒。眼下我手牌是打击、{TM.card_name('THUNDERCLAP')}、燃烧、耸肩无视，药水有格挡药水和火焰药水。这一回合里，它们当中哪些还能用出去？把能用的名称用顿号隔开列出来；一个都不能用就写“没有”。",
    ),
    (
        "PHANTASMAL_GARDENERS_ELITE/skittish10/0",
        "dialogue",
        "unit:点",
        "A10，花园幽灵鳗里我盯住其中一只，这回合给它连吃三张6点的打击。它最后掉了几点血？",
    ),
    (
        "PHANTASMAL_GARDENERS_ELITE/app/skittish/0/2/TWIN_STRIKE/1",
        "colloquial",
        "bracket",
        "进阶0，我这回合把两张双重打击（每张两下、各5点）都砸在同一只花园幽灵鳗身上，它总共少多少血？",
    ),
    (
        "PHANTASMAL_GARDENERS_ELITE/hand/order/10/STRIKE_IRONCLAD/5",
        "dialogue",
        "unit:点",
        "A10，同一回合对同一只花园幽灵鳗，我先出打击，再出双重打击。它一共掉几点血？",
    ),
    (
        "SKULKING_COLONY_ELITE/app/shell/0/双重打击/0",
        "dialogue",
        "unit:点",
        "进阶0，第1回合我用3张双重打击对鬼祟珊瑚群打了共30点伤害，它实际掉几点血？",
    ),
    (
        "SKULKING_COLONY_ELITE/hand/shell/0/3STRIKE_IRONCLAD/1",
        "dialogue",
        "reason",
        "进阶0，鬼祟珊瑚群满血75。第1回合和第2回合我各打出18点伤害，两回合下来它还剩多少血？",
    ),
    (
        "SKULKING_COLONY_ELITE/hand/shell/10/3STRIKE_IRONCLAD/2",
        "distractor",
        "bracket",
        "我在第一幕地图上绕了点路才碰到它。A10的鬼祟珊瑚群满血80，我第1、2回合各打出18点伤害。两回合后它剩多少血？",
    ),
    (
        "TERROR_EEL_ELITE/shriek/10/0",
        "dialogue",
        "yn:会/不会",
        "A10，骇鳗现在108血。我这回合打掉它42点，它下一个敌人回合会攻击吗？",
    ),
    (
        "TERROR_EEL_ELITE/vigor10/1",
        "colloquial",
        "unit:点",
        "进阶10，骇鳗用完撕扯后紧接着撞击（它没有力量），这一下打多少？",
    ),
    (
        "TERROR_EEL_ELITE/app/shriek/0/140/108/2",
        "dialogue",
        "yn:会/不会",
        "进阶0，骇鳗140血，尖叫是70。我这回合打了它32点。它下个敌人回合会出手攻击我吗？",
    ),
    (
        "TERROR_EEL_ELITE/hand/shriek2/0/重锤/3",
        "negation",
        "yn:对/不对",
        "进阶0，骇鳗还有76血，我一张重锤打掉它32点。有人说“它下回合照样会攻击你”，这话对吗？",
    ),
    (
        "BYGONE_EFFIGY_ELITE/slash3/0",
        "colloquial",
        "unit:点",
        "进阶0打旧日雕像，它头一回用斩击——招式本身13点，而它此时攒了10点力量。我零格挡，会挨多少伤害？",
    ),
    (
        "BYGONE_EFFIGY_ELITE/app/slow/0/3/1",
        "dialogue",
        "unit:点",
        f"进阶0，这回合我已经出过3张牌了，再对旧日雕像打一张6点的{TM.card_name('ANGER')}，能打出多少伤害？",
    ),
    (
        "BYGONE_EFFIGY_ELITE/hand/slow2/0/3/BLUDGEON/5",
        "dialogue",
        "bracket",
        f"进阶0打旧日雕像，这回合我已经打了3张{TM.card_name('ANGER')}，接着再打一张升级重锤（42点）。重锤这一下打出多少伤害？",
    ),
    (
        "BYGONE_EFFIGY_ELITE/hand/slow2/10/3/BLUDGEON/6",
        "en_q_zh_a",
        "num_en",
        "Ascension 10 against Bygone Effigy: this turn I have already played three Angers (the 0-cost 6-damage attack), and then I play an upgraded Bludgeon (42 damage). How much damage does the Bludgeon deal?",
    ),
    (
        "BYRDONIS_ELITE/peck/10/0",
        "colloquial",
        "unit:点",
        "A10，多尼斯异鸟第4次出手是啄击，每一段打我多少？（我没有格挡也没有减伤）",
    ),
    (
        "BYRDONIS_ELITE/app/terr/0/2/1",
        "dialogue",
        "kv",
        "进阶0，多尼斯异鸟第二次出手（我无格挡、无减伤）。这一招打几段，每段多少？",
        {"names": ["段", "每段"]},
    ),
    (
        "BYRDONIS_ELITE/hand/peck/0/2/6",
        "dialogue",
        "unit:点",
        "进阶0，多尼斯异鸟第4次出手是啄击，打3段，它已经有3点力量。我有10点格挡，会掉几点血？",
    ),
    (
        "BYRDONIS_ELITE/hand/peck/10/2/7",
        "colloquial",
        "reason",
        "A10的多尼斯异鸟第4次出手用啄击（3段，它身上已有3点力量），我身上10点格挡。我掉几点血？",
    ),
    (
        "PHROG_PARASITE_ELITE/death_x/0",
        "colloquial",
        "unit:只",
        "异蛙寄生虫死掉的时候会召唤出几只扭动虫？",
    ),
    (
        "PHROG_PARASITE_ELITE/hand/infection/10/2/1",
        "dialogue",
        "unit:点",
        "A10，回合结束时我手里有1张感染，身上10点格挡。感染会让我掉多少血？",
    ),
    (
        "DECIMILLIPEDE_ELITE/reattach_hp/0",
        "colloquial",
        "c3n",
        "残杀千足虫的某一段接回去复活时，有多少生命？",
    ),
    (
        "DECIMILLIPEDE_ELITE/hand/reattach/0/3/1",
        "dialogue",
        "kv",
        "进阶0，第3回合我先干掉了残杀千足虫的其中一节，另外两节还在。我最迟得在第几个我方回合把那两节也收掉，才能让死掉的那节来不及复活？要是它复活了，会有多少生命？",
        {"names": ["最晚回合", "复活时生命"]},
    ),
    (
        "DECIMILLIPEDE_ELITE/hand/reattach/10/3/2",
        "colloquial",
        "jsonm",
        "A10，第3回合我解决掉残杀千足虫的一段，另两段还活着。剩下两段最晚得在第几个玩家回合内打死，才能阻止那一段复活？以及它复活时的生命是多少？",
        {"keys": ["latest_turn", "revive_hp"]},
    ),
    (
        "ENTOMANCER_ELITE/app/hive/0/2/TWIN_STRIKE/0",
        "dialogue",
        "unit:张",
        "进阶0，蜂群术士的人体蜂房是2层。我用一张双重打击（打两段）打中它，会有几张晕眩被塞进我的抽牌堆？",
    ),
    (
        "ENTOMANCER_ELITE/hand/hive/0/SWORD_BOOMERANG/2",
        "colloquial",
        "bracket",
        "进阶0，蜂群术士的人体蜂房已经3层了。我打出一张飞剑回旋镖（随机3段），它往我抽牌堆里塞几张晕眩？",
    ),
    (
        "ENTOMANCER_ELITE/hand/hive/10/SWORD_BOOMERANG/3",
        "dialogue",
        "unit:张",
        "A10，蜂群术士的人体蜂房3层，我甩出一张飞剑回旋镖（3段随机）。我的抽牌堆会多出几张晕眩？",
    ),
    (
        "INFESTED_PRISMS_ELITE/taint/10/0",
        "dialogue",
        "unit:点",
        "A10第一回合，我面对感染棱柱只出了两张防御，格挡合计10。它接着用17点的刺击戳我，我实际少几点血？",
    ),
    (
        "INFESTED_PRISMS_ELITE/pulsate/1",
        "colloquial",
        "unit:层",
        "进阶0，感染棱柱用过一次脉动之后，我每打出一张技能会拿到几层污染？",
    ),
    (
        "INFESTED_PRISMS_ELITE/app/taint/0/1/2",
        "dialogue",
        "reason",
        "进阶0开局，我对感染棱柱打了1张防御（5点格挡）就结束回合。它的刺击让我掉多少血？",
    ),
    (
        "INFESTED_PRISMS_ELITE/hand/taint/0/WHIRLWIND/2/4",
        "dialogue",
        "kv",
        "进阶0，感染棱柱这回合要用旋风（打3段）。我打了2张防御，共10点格挡。它每段打多少？我掉几点血？",
        {"names": ["每一段", "我的掉血"]},
    ),
    (
        "INFESTED_PRISMS_ELITE/hand/taint/10/WHIRLWIND/2/5",
        "colloquial",
        "jsonm",
        "A10，感染棱柱准备放旋风（3段），我出了2张防御（10点格挡）。旋风每段伤害和我实际掉的血各是多少？",
        {"keys": ["per_hit", "hp_lost"]},
    ),
    (
        "KNIGHTS_ELITE/dampen_kill_x/0",
        "dialogue",
        "c3n",
        "我有一张升级重锤（42点），魔法骑士的抑制期间它被打回了未升级。我把魔法骑士打死以后，这张牌会怎样？",
    ),
    (
        "KNIGHTS_ELITE/hex_kill/1",
        "negation",
        "yn:对/不对",
        "朋友说：“幽灵骑士死了以后，你回合结束时手里剩的牌照样会被消耗。”他说得对吗？",
    ),
    (
        "KNIGHTS_ELITE/app/hex/0/1/2",
        "dialogue",
        "unit:张",
        "进阶0，幽灵骑士活着，恶咒也已经生效。这回合我只出了1张牌，按下结束时手上留着4张。这4张里会有几张被消耗掉？",
    ),
    (
        "KNIGHTS_ELITE/app/dampen/10/TWIN_STRIKE/3",
        "dialogue",
        "kv",
        "A10，魔法骑士还活着，而且它的抑制已经落在我身上。现在我把一张升级过的双重打击（原本每下7点、打两下）甩向连枷骑士，实际会打出几段、每段几点？",
        {"names": ["段", "每段伤害值"]},
    ),
    (
        "KNIGHTS_ELITE/hand/order/10/MagiKnight/5",
        "dialogue",
        "unit:张",
        "A10，恶咒和抑制都已经上身了，我先把魔法骑士打死。回合结束时手里剩下的4张牌会被消耗几张？",
    ),
    (
        "MECHA_KNIGHT_ELITE/flame_x/0",
        "dialogue",
        "unit:点",
        "机甲骑士喷完火之后，我一张灼伤都没处理就结束回合（身上没格挡）。灼伤总共让我受多少伤害？",
    ),
    (
        "MECHA_KNIGHT_ELITE/cleave/1",
        "colloquial",
        "bracket",
        "进阶0，机甲骑士先举起蓄力拿了5点力量，随后第一次重斩（招式基础35）砍向零格挡的我。我挨多少伤害？",
    ),
    (
        "MECHA_KNIGHT_ELITE/app/cleave/10/2/2",
        "dialogue",
        "unit:点",
        "A10，我一直不去打机甲骑士。它第二次重斩会打我多少（我没格挡）？",
    ),
    (
        "MECHA_KNIGHT_ELITE/hand/full/10/1/3",
        "dialogue",
        "short",
        "A10，机甲骑士马上要用喷火器了。我手里正好10张牌（带着符文金字塔，回合结束不弃牌）。那4张灼伤会去哪儿？",
        {
            "accepted": ["弃牌堆", "弃牌区"],
            "space": ["手牌", "弃牌堆", "抽牌堆", "消耗牌堆"],
        },
    ),
    (
        "SOUL_NEXUS_ELITE/drain_x/0",
        "colloquial",
        "c3n",
        "灵魂枢纽的汲取生命，除了打伤害还附带什么效果？",
    ),
    (
        "SOUL_NEXUS_ELITE/hand/drainweak/10/BLUDGEON/1",
        "dialogue",
        "unit:点",
        "A10，灵魂枢纽上一个动作是汲取生命。轮到我时，我砸出一张42点的升级重锤，实际打出多少伤害？",
    ),
]

# ---------------------------------------------------------------- 机制推断（主题库为四选一，题干逐题改写）

MECH = "mechanism/"
MECH_ITEMS: list[tuple[Any, ...]] = [
    (
        "cards/SPOILS_OF_BATTLE/1/exam",
        "reverse",
        "c3n",
        "我打出战利品，铸造时新造出了一把君王之剑。这场战斗里本来正好已经有一把剑了。那把旧剑当时在哪里，才会出现这个结果？",
    ),
    (
        "relics/KUSARIGAMA/1/exam",
        "reverse",
        "c5n",
        "看战斗回放：一张攻击牌触发了锁镰，结算完以后锁镰挑中了敌人甲。下面哪种情形能对上这段回放？",
    ),
    (
        "monsters/CEREMONIAL_BEAST/2/exam",
        "reverse",
        "c3na",
        "仪式兽没有被额外的行动改写，接下来连续三次行动依次是：只攻击、攻击加力量、带昏眩的吼叫。在这三次之前，它刚做完的是什么？",
    ),
    (
        "relics/HORN_CLEAT/1/exam",
        "colloquial",
        "c3n",
        "只看两件事：回合开始时格挡照常清空，以及船夹板。某次回合开始结算完，船夹板这次刚给的格挡还留着。哪种顺序会造成这个结果？",
    ),
    (
        "relics/TRI_BOOMERANG/1/exam",
        "reverse",
        "c5n",
        "正常操作下，拿到三刃回旋镖后游戏真的让我手动选牌了，也没有别的东西在要我选牌。符合本能附魔条件的候选牌有几张，才能解释这一点？",
    ),
    (
        "monsters/VINE_SHAMBLER/2/exam",
        "reverse",
        "c3n",
        "我身上本来就有若干层缠结，藤蔓蹒跚者又给我上了一次，结果马上变成了6层。它上之前我有几层？",
    ),
    (
        "cards/SUCKER_PUNCH/1/exam",
        "colloquial",
        "c5n",
        "敌人本来没有虚弱，我用升级的突然一拳成功给它上了虚弱。它一直活着，战斗也没结束，期间没有任何别的效果再给它加虚弱。现在它的虚弱从2层掉到了1层——这是在什么时间点？",
    ),
    (
        "cards/TYRANNY/1/exam",
        "reverse",
        "c3n",
        "某次暴政结算时直接把我整手牌都消耗了，并没有弹出让我选牌的界面。战斗正常、也没有别的待选项。结算前是什么状态？",
    ),
    (
        "relics/HAND_DRILL/1/exam",
        "colloquial",
        "c5n",
        "我带着手钻，有个敌人的格挡被打破了，手钻也因此触发。倒推一下是谁打破的格挡：下面哪一组里的两种来源都能让手钻触发？",
    ),
    (
        "monsters/DENSE_VEGETATION_WRIGGLER/1/exam",
        "reverse",
        "c3n",
        "茂密的植被里四只扭动虫都没有额外指定起手槽位。我只知道其中一只第一招用了扭动。它一开始可能站在哪儿？挑出完整的候选组。",
    ),
    (
        "cards/FEAR/fear_1/exam",
        "reverse",
        "c3",
        "恐惧打出伤害的那一刻，目标身上已经有易伤了。哪种情况能解释？",
    ),
    (
        "cards/EXPOSE/1/exam",
        "reverse",
        "c5n",
        "一次暴露确实走到了打破格挡的那一步结算。目标一开始是什么状态？",
    ),
    (
        "potions/DROPLET_OF_PRECOGNITION/1/exam",
        "dialogue",
        "c3n",
        "我喝了预知之滴，没让我选牌，却自动有一张牌从抽牌堆进了手里。假设手牌没满，喝之前是什么情况？",
    ),
    (
        "cards/UNMOVABLE/1/exam",
        "reverse",
        "c5n",
        "同一回合我连续打了两张不同的、都没升级的防御，两张都各给了10点格挡。没有其他格挡修正。在这之前是什么状态？",
    ),
    (
        "cards/TEMPEST/1/exam",
        "reverse",
        "c3n",
        "没升级的暴风雨结算时我剩余能量已经是0，可它还是生成了3个闪电球。没有其他修正。下面哪条记录对得上？",
    ),
    (
        "monsters/HUNTER_KILLER/1/exam",
        "colloquial",
        "c3n",
        "战斗记录里，猎人杀手刚做了一次给人上柔嫩的行动。这一步在它正常的行动顺序里处于什么位置？",
    ),
    (
        "monsters/FUZZY_WURM_CRAWLER/1/exam",
        "reverse",
        "c5n",
        "从开打起记下毛绒伏地虫的行动，发现有两次挨着的行动都是攻击。按它固定的循环，这两次是第几次和第几次？",
    ),
    (
        "potions/ATTACK_POTION/1/exam",
        "colloquial",
        "c3n",
        "攻击药水给出的候选里出现了一张攻击牌。关于这张牌是从哪来的，下面哪一项一定成立？",
    ),
    (
        "cards/EXPOSE/2/exam",
        "reverse",
        "c5n",
        "敌人原本没有易伤，只挨过一次暴露，之后没有任何东西改变它的易伤。现在它是2层易伤，而且上完以后至少过了一次敌方回合结束。怎么做到的？",
    ),
    (
        "cards/CATASTROPHE/1/exam",
        "colloquial",
        "c3n",
        "横祸某次随机挑牌时，把一张打不出的牌也算进了候选。当时的抽牌堆可能是什么样？",
    ),
    (
        "cards/SPECTRUM_SHIFT/1/exam",
        "reverse",
        "c3na",
        "光谱偏移从0层一路叠到了3层，中间没有其他能力增减。施放记录是哪一种？",
    ),
    (
        "cards/MIRAGE/1/exam",
        "reverse",
        "c5n",
        "蜃景结算完后，有个敌人身上还挂着中毒，但这份中毒没有被算进去。是什么状态导致的？",
    ),
    (
        "cards/DEATHBRINGER/1/exam",
        "reverse",
        "c3n",
        "敌人甲和乙始终活着。记录器在死亡使者结算到一半时暂停，只记下每个敌人身上对应状态有没有被这次结算处理过。下面哪份记录可能出现？",
    ),
    (
        "cards/CAPTURE_SPIRIT/2/exam",
        "reverse",
        "c3n",
        "没有其他效果干扰，我看到捕捉灵魂新生成的灵魂全都是没升级的。反过来推，来源那张捕捉灵魂的升级状态该怎么判断？",
    ),
    (
        "monsters/BATTLE_FRIEND_V1/1/exam",
        "negation",
        "c3n",
        "有人觉得战斗好伙伴V1.0的空行动只是在为后面的攻击蓄力。下面哪条它实际的行动规律能推翻这个说法？",
    ),
    (
        "potions/GAMBLERS_BREW/1/exam",
        "colloquial",
        "c5n",
        "什么情况下赌徒特酿会直接结束结算，根本不让我选要弃哪些牌？",
    ),
    (
        "relics/PAPER_PHROG/1/exam",
        "reverse",
        "c3n",
        "某次伤害结算确实吃到了纸蛙的额外易伤加成。由此可以确定伤害来源满足什么条件？",
    ),
    (
        "monsters/SLIMED_BERSERKER/1/exam",
        "reverse",
        "c3n",
        "史莱姆狂战士从开战起正常行动，现在正准备再一次塞入黏液。它之前已经做完了几次行动？",
    ),
    (
        "monsters/INFESTED_PRISM/1/exam",
        "reverse",
        "c5n",
        "感染棱柱刚打完一次三连击。按它正常的循环往回推，三连击前面紧挨着的那次行动是什么？",
    ),
    (
        "cards/BIASED_COGNITION/1/exam",
        "reverse",
        "c3",
        "偏差认知这次扣了1点集中，扣完正好是-1。没有其他效果，扣之前集中是多少？",
    ),
    (
        "monsters/EXOSKELETON/1/exam",
        "reverse",
        "c3n",
        "有只外骨骼虫第一个动作是强化，而且没有专门为它指定出生槽位。它在哪个出生槽位？",
    ),
    (
        "cards/SCAVENGE/1/exam",
        "reverse",
        "c3n",
        "内存清理既没消耗任何手牌，也没让我选牌，却照样给了下回合能量的效果。它开始结算时我手里是什么情况？",
    ),
    (
        "monsters/LIVING_SHIELD/2/exam",
        "reverse",
        "c3n",
        "一只活体盾刚刚有了新的活着的盟友，可下一招还是强化攻击，中间没有别的状态变化。之前它经历了什么？",
    ),
    (
        "monsters/THE_INSATIABLE/1/exam",
        "reverse",
        "c3na",
        "照常打无厌沙虫时，我看到它连着两个回合都在双段攻击。那么在这两下之前，它刚做的那个动作是什么？",
    ),
    (
        "monsters/GLOBE_HEAD/1/exam",
        "reverse",
        "c5n",
        "电球头刚做完一个动作，下一个意图变成了三连击。按它的固定循环，刚做完的是哪一种？",
    ),
    (
        "monsters/LEAF_SLIME_M/1/exam",
        "reverse",
        "c3n",
        "一份正常的战斗记录写着树叶史莱姆（中）下一招要塞入黏液，但没记它已经行动了几次。哪个次数对得上？",
    ),
    (
        "cards/DISCOVERY/2/exam",
        "reverse",
        "c3",
        "一段记录只留下了“发现给出的候选全是没升级的牌”。没有其他效果，那张打出的发现是升级过的还是没升级的？",
    ),
    (
        "monsters/GUARDBOT/1/exam",
        "reverse",
        "c5n",
        "守护机器人做完一次防御行动，正好有两个敌人因此得到了格挡。场面是什么样的？",
    ),
    (
        "cards/ASSASSINATE/1/exam",
        "colloquial",
        "c3n",
        "敌人原本没有易伤。我一张刺杀打出了正常伤害，结算后敌人挂上了易伤，但这一下伤害没被新上的易伤放大。结算顺序是怎样的？",
    ),
    (
        "potions/WEAK_POTION/1/exam",
        "reverse",
        "c5n",
        "单人战斗，敌人原本没虚弱，挨了一瓶虚弱药水。后来记录显示它只剩1层虚弱，它一直活着，也没有别的东西加减虚弱。这是过了多久？",
    ),
    (
        "cards/WROUGHT_IN_WAR/1/exam",
        "reverse",
        "c3n",
        "战火铸就某次结算时，没找到能阻止新建的旧君王之剑，于是造了一把新剑。打出前旧剑是怎么分布的？",
    ),
    (
        "cards/BREAK/2/exam",
        "reverse",
        "c3n",
        "敌人本来没有易伤，只被没升级的破击上过一次易伤，之后一直活着、也没别的东西改易伤。记录里现在剩2层。这是过了几次敌方回合结束？",
    ),
    (
        "cards/BRAND/1/exam",
        "reverse",
        "c3na",
        "烙印这次结算一张手牌都没消耗，但还是给了力量。没有别的效果插手。它做消耗判断的时候我手里是什么情况？",
    ),
    (
        "cards/BEAT_INTO_SHAPE/1/exam",
        "reverse",
        "c5n",
        "锻打成型这次铸造新造了一把君王之剑，同时还强化了之前唯一的那把旧剑。结算前旧剑在哪？",
    ),
    (
        "relics/PAELS_CLAW/1/exam",
        "reverse",
        "c3n",
        "捡起佩尔之爪后，主牌组里有一张牌拿到了这次附魔。捡之前那张牌是什么样的？（选项里都不是状态牌或诅咒牌）",
    ),
    (
        "cards/HAUNT/1/exam",
        "reverse",
        "c5n",
        "我打出一张灵魂后，纠缠只随机挑中了一个敌人，让它一次掉了16点血。没有其他效果。我之前打出的纠缠是哪种组合？",
    ),
    (
        "monsters/FLAIL_KNIGHT/1/exam",
        "colloquial",
        "c3n",
        f"我看到连枷骑士下一个动作是{TM.move_label('FLAIL_KNIGHT', 'WAR_CHANT')}。下面哪段战斗经过和这个对得上？",
    ),
    (
        "cards/BEAM_CELL/2/exam",
        "reverse",
        "c3n",
        "敌人本来没有易伤，后来只挨了一次升级的光束射线，一直活着。检查时它正好剩1层易伤，这是什么时候？",
    ),
    (
        "monsters/VINE_SHAMBLER/1/exam",
        "reverse",
        "c5n",
        "藤蔓蹒跚者刚做完一个动作，下一个是带缠结的攻击。刚做完的是哪种？",
    ),
    (
        "cards/STORM_OF_STEEL/1/exam",
        "reverse",
        "c3",
        "钢铁风暴最后造出了3张小刀，期间没有别的东西改动手牌。它开始弃牌时我手里是什么状态？",
    ),
    (
        "cards/ONE_TWO_PUNCH/1/exam",
        "colloquial",
        "c3n",
        "所有连环拳都没升级，都在同一回合里打、能量够用。哪段操作做完之后，连环拳正好还剩一次让攻击牌重复打出的机会？",
    ),
    (
        "cards/SNAP/1/exam",
        "reverse",
        "c5n",
        "响指攻击完战斗还在继续，我手里只剩一张防御和一张愤怒。没有弹出选牌界面，愤怒自动拿到了保留。原本是什么状态？",
    ),
    (
        "monsters/ENTOMANCER/1/exam",
        "reverse",
        "c3n",
        "蜂群术士强化了一次，力量加了2点，人体蜂房层数没变。强化之前是什么状态？",
    ),
    (
        "relics/CLAWS/2/exam",
        "reverse",
        "c5n",
        "利爪变化之后，防御变成了升级的撕咬，愤怒变成了没升级的撕咬。这两张原牌各自升没升级？",
    ),
    (
        "cards/FEEL_NO_PAIN/1/exam",
        "reverse",
        "c3n",
        "没有别的东西影响格挡时，我发现每消耗一张牌，无惧疼痛们加起来给我7点格挡。生效的无惧疼痛是哪一组？",
    ),
    (
        "cards/UP_MY_SLEEVE/1/exam",
        "reverse",
        "c3n",
        "没有其他改费效果时，一张袖里乾坤身上还留着它自己效果带来的减费。是什么经历造成的？",
    ),
    (
        "cards/HAND_TRICK/1/exam",
        "reverse",
        "c5n",
        "手上技法已经打开了选牌界面，可我手里的一张防御没出现在候选里。这张防御是什么状态？",
    ),
    (
        "monsters/KIN_FOLLOWER/1/exam",
        "reverse",
        "c3n",
        f"没有另外指定生成槽位时，如果一个同族信徒第一回合就跳了{TM.move_label('KIN_FOLLOWER', 'POWER_DANCE')}，它可能站在哪些位置？",
    ),
    (
        "cards/MACHINE_LEARNING/1/exam",
        "reverse",
        "c3na",
        "某次回合开始时，机器学习额外给了我3张抽牌，没有其他效果。生效的是哪种组合？",
    ),
    (
        "cards/TRANSFIGURE/1/exam",
        "colloquial",
        "c3n",
        "什么样的手牌情况会让重构自动选定目标、而不打开选牌流程？",
    ),
    (
        "cards/ALL_FOR_ONE/1/exam",
        "reverse",
        "c5n",
        "一张普通的、不是X费的技能牌，在万物一心结算时通过了零费筛选。它的原始费用和当前实际费用是多少？",
    ),
    (
        "monsters/MECHA_KNIGHT/1/exam",
        "reverse",
        "c3n",
        f"机甲骑士已经至少用过一次{TM.move_label('MECHA_KNIGHT', 'HEAVY_CLEAVE')}。后来某个动作结束后，接下来三个动作依次是{TM.move_label('MECHA_KNIGHT', 'FLAMETHROWER')}、{TM.move_label('MECHA_KNIGHT', 'WINDUP')}、{TM.move_label('MECHA_KNIGHT', 'HEAVY_CLEAVE')}。刚结束的那个动作是什么？",
    ),
    (
        "cards/CALCULATED_GAMBLE/1/exam",
        "reverse",
        "c3n",
        "计算下注给自己定下的抽牌数是3张（不算别的效果额外抽的）。由此能推出什么？",
    ),
    (
        "cards/STARDUST/1/exam",
        "reverse",
        "c5n",
        "一次还没有任何星星消耗记录的星尘结算，打出了3次基础攻击，星星也清零了。没有额外次数修正。结算前我是什么状态？",
    ),
    (
        "monsters/LOUSE_PROGENITOR/1/exam",
        "reverse",
        "c3n",
        f"虱虫之祖下一招要{TM.move_label('LOUSE_PROGENITOR', 'POUNCE')}了。从开场算，它已经完成的行动总数可能是多少？",
    ),
    (
        "cards/JACK_OF_ALL_TRADES/2/exam",
        "reverse",
        "c3n",
        "我记下了两张由花样百出生成的妙计。按它的去重规则，下面哪种来源记录说得通？",
    ),
    (
        "cards/SECRET_WEAPON/1/exam",
        "reverse",
        "c5n",
        "秘密武器结算时让我从候选里挑一张牌。牌堆怎么分布才会出现这一步？",
    ),
    (
        "monsters/BYGONE_EFFIGY/1/exam",
        "negation",
        "c3n",
        "旧日雕像正常活着、连续行动。下面哪一份行动记录跟它的固定流程对不上？",
    ),
    (
        "relics/CENTENNIAL_PUZZLE/1/exam",
        "reverse",
        "c3n",
        "想出现“百年积木一张牌都没给我，但这场的触发机会已经用掉了”，需要什么经历？",
    ),
    (
        "cards/CALAMITY/1/exam",
        "negation",
        "c3n",
        "甲、乙代表两张不同的候选攻击牌。哪条记录能推翻“劫难在同一次触发里不会生成同名牌”这个说法？",
    ),
]

# 疯狂科学与公告机制（全部 32 道）
PATCH_ITEMS: list[tuple[Any, ...]] = [
    (
        "merged_v5/exam/mad_science/event/exam/violence_in_skill",
        "dialogue",
        "yn:有可能/不可能",
        "打造时间（Tinker Time）事件里我选了护具，也就是技能牌型。接下来给我的附加效果里，有可能出现“暴力”吗？",
    ),
    (
        "merged_v5/exam/mad_science/event/exam/wisdom_in_skill",
        "zh_q_en_a",
        "yn_en",
        "在打造时间（Tinker Time）里选择护具（技能牌）之后，附加效果中会不会出现“智慧”这个选项？",
    ),
    (
        "merged_v5/exam/mad_science/variant/Attack/Violence/exam/strength3",
        "dialogue",
        "unit:点",
        "我身上3点力量，对一个没格挡的敌人打出武器＋暴力版本的疯狂科学。敌人总共掉多少血？",
    ),
    (
        "merged_v5/exam/mad_science/variant/Attack/Sapping/exam/strength3",
        "colloquial",
        "bracket",
        "3点力量时，把武器＋削弱的疯狂科学打在一个没格挡、也没易伤的敌人身上，这一下它掉多少血？",
    ),
    (
        "merged_v5/exam/mad_science/variant/Attack/Choking/exam/followup",
        "dialogue",
        "reason",
        "我力量为0。这回合我先把武器＋扼杀版本的疯狂科学打向一个零格挡的敌人，之后又出了2张防御。整回合下来，那个敌人一共掉了多少血？",
    ),
    (
        "merged_v5/exam/mad_science/variant/Skill/Energized/exam/energy",
        "dialogue",
        "unit:点",
        "我有3点能量，打出一张护具＋充能的疯狂科学（耗能1）。打完还剩几点能量？",
    ),
    (
        "merged_v5/exam/mad_science/variant/Power/Expertise/exam/defend",
        "colloquial",
        "unit:点",
        "我原本没有敏捷。先打出装置＋专长的疯狂科学，再打一张5点格挡的防御，这张防御实际给多少格挡？",
    ),
    (
        "merged_v5/exam/mad_science/variant/Power/Curious/exam/inflame",
        "dialogue",
        "fill",
        "填空：打出装置＋好奇的疯狂科学以后，再打一张原本1费的能力牌燃烧，需要花____点能量。",
    ),
    (
        "merged_v5/exam/mad_science/variant/Power/Improvement/exam/when",
        "negation",
        "yn:对/不对",
        "有人说：“装置＋精进的疯狂科学一打出来，就会马上升级一张牌。”这话对吗？",
    ),
    (
        "merged_v5/exam/patch_mechanic/orb_before_doom/enemy4",
        "dialogue",
        "c3",
        "故障机器人，我还剩10点生命，自己身上15层灾厄，只有一个闪电球、没有集中。唯一的敌人4点血、没格挡。我不再出牌直接结束回合，回合结束的结算走完后会怎样？",
    ),
    (
        "merged_v5/exam/patch_mechanic/regen_before_doom/doom20",
        "dialogue",
        "short",
        "我只剩10点生命，身上挂着20层灾厄。我喝下再生药水（5层再生）然后直接结束回合。回合结束结算完后，结局是“我赢”“我死”还是“继续打”？",
        {
            "accepted": ["我死", "我死了", "死", "玩家死亡"],
            "space": ["我赢", "我死", "继续打"],
        },
    ),
    (
        "merged_v5/exam/patch_mechanic/eidolon/dazed",
        "dialogue",
        "yn:会/不会",
        "我的消耗牌堆里有恐惧、玷污和晕眩。打出幻景以后，那张晕眩会被打出来吗？",
    ),
    (
        "merged_v5/exam/patch_mechanic/eidolon/dmg",
        "dialogue",
        "unit:点",
        "我的消耗牌堆里躺着三张牌：恐惧（打7点、上1层易伤）、玷污（打13点）、晕眩。敌人身上既没有易伤也没有格挡。这时我打出幻景，敌人总共会少多少血？",
    ),
    (
        "merged_v5/exam/patch_mechanic/times_up/retain",
        "negation",
        "yn:对/不对",
        "“升级后的大限已至如果留在手里没打，回合结束时会被弃掉。”这句话对不对？",
    ),
    (
        "merged_v5/exam/patch_mechanic/shatter/dmg_up",
        "colloquial",
        "unit:点",
        "球栏里只有1个闪电球（没有集中），我对唯一一个没格挡的敌人打出升级后的打碎。它一共掉多少血？",
    ),
    (
        "merged_v5/exam/patch_mechanic/synchronize/up",
        "colloquial",
        "unit:点",
        "球栏里有一个闪电球和一个冰霜球，我打出升级后的同步。本回合能拿到几点集中？",
    ),
    (
        "merged_v5/exam/patch_mechanic/hyperbeam/next",
        "dialogue",
        "unit:点",
        "我本来0点集中，打出超能光束后结束回合。到下回合开始，我的集中是多少？",
    ),
    (
        "merged_v5/exam/patch_mechanic/fuel/up",
        "cloze",
        "fill",
        "填空：打出一张升级过的燃料（燃料+），能获得____点能量。",
    ),
    (
        "merged_v5/exam/patch_mechanic/expertise/up",
        "dialogue",
        "unit:张",
        "我手里只有一张升级后的独门技术，把它打出去以后，手里会有几张牌？",
    ),
    (
        "merged_v5/exam/patch_mechanic/outbreak/up",
        "dialogue",
        "kv",
        "敌人原本没有中毒也没有格挡，我打出升级后的毒性爆发。敌人当场掉多少血？身上还剩几层中毒？",
        {"names": ["当场掉血", "剩下的中毒"]},
    ),
    (
        "merged_v5/exam/patch_mechanic/well_laid_plans/cost_up",
        "colloquial",
        "unit:费",
        "升级之后的计划妥当，打出要几点能量？",
    ),
    (
        "merged_v5/exam/patch_mechanic/tracking/percent",
        "colloquial",
        "unit:%",
        "跟踪生效的时候，处于虚弱的敌人吃到的攻击伤害会提高百分之几？",
    ),
    (
        "merged_v5/exam/patch_mechanic/regalite/second",
        "dialogue",
        "yn:会/不会",
        "我带着君王矿石。同一回合里第二次生成牌的时候，还会再给我格挡吗？",
    ),
    (
        "merged_v5/exam/patch_mechanic/guiding_star/next",
        "dialogue",
        "unit:张",
        "这回合我打出了一张没升级的引导之星。正常每回合抽5张的话，下回合开始时我手里有几张牌？",
    ),
    (
        "merged_v5/exam/patch_mechanic/diamond_diadem/t2",
        "dialogue",
        "reason",
        "我带着钻石头冠，第1回合一张牌都没出，结束回合后被敌人打了12点。第2回合开始时我还剩多少格挡？",
    ),
    (
        "merged_v5/exam/patch_mechanic/toasty_mittens/t2",
        "colloquial",
        "unit:点",
        "带着烘焙手套、没有别的力量来源。第2回合开始的结算走完以后，我有几点力量？",
    ),
    (
        "merged_v5/exam/patch_mechanic/ambergris/turn",
        "dialogue",
        "yn:会/不会",
        "战斗中我喝下龙涎香，然后结束回合。接下来是敌人先行动吗？回答“会”表示敌人先动，“不会”表示不是敌人先动。",
    ),
    (
        "merged_v5/exam/patch_mechanic/history_course/dmg",
        "dialogue",
        "unit:点",
        "我带着历史课。第1回合先打了一张6点的打击，再打一张防御。第2回合开始时，历史课复制出来的那张牌对没格挡的敌人打多少伤害？",
    ),
    (
        "merged_v5/exam/patch_mechanic/emotion_chip_cables/chip",
        "colloquial",
        "reason",
        "我球栏里就1个闪电球，集中为0；遗物方面只有情感芯片，没有镀金缆线。这一回合敌人让我掉了血。那么从我结束回合到下个回合开始这段时间，闪电球的被动总共造成多少伤害？",
    ),
    (
        "merged_v5/exam/patch_mechanic/lamp_artifact/second",
        "dialogue",
        "unit:层",
        "我带着不安油灯，敌人有1层人工制品。我连打两张没升级的中和（各上1层虚弱），第一张被人工制品挡掉了。第二张打完后敌人有几层虚弱？",
    ),
    (
        "merged_v5/exam/patch_mechanic/expose_hand_drill/vuln",
        "colloquial",
        "bracket",
        "带着手钻，敌人原本10点格挡、没有易伤。我打出一张没升级的暴露，之后敌人身上一共有几层易伤？",
    ),
    (
        "merged_v5/exam/patch_mechanic/axebot/second",
        "colloquial",
        "unit:点",
        "进阶0，巨斧机器人已经复活过两次了，这时候它的生命上限是多少？",
    ),
]

# ---------------------------------------------------------------- 游戏结构（30）

STRUCT = "structure-full-v0/"
STRUCT_ITEMS: list[tuple[Any, ...]] = [
    (
        "world/enemy/myte/exam/0",
        "colloquial",
        "c3n",
        "异螨这个敌人会在哪些战斗里出现？挑出把它全部出场类型列全的那一项。",
    ),
    (
        "structure.rules.ascension_5/exam/0",
        "colloquial",
        "unit:张",
        "进阶从4升到5，初始牌组里会多出几张进阶之灾？",
    ),
    (
        "structure.rules.hand_limit/exam/0",
        "cloze",
        "fill",
        "填空：正常情况下手牌最多能放____张。",
    ),
    (
        "world/enemy/seapunk/exam/0",
        "reverse",
        "c5n",
        "在哪些战斗里能遇到海洋混混？选出完整列出它出现场合的一项。",
    ),
    (
        "enchantments/VIGOROUS/exam/0",
        "dialogue",
        "unit:点",
        "我有一张基础伤害6、带4层活力的单段攻击牌，这是同一场战斗里第二次打出它。没有其他修正、目标没格挡，它打多少伤害？",
    ),
    (
        "world/enemy/bowlbug_rock/exam/0",
        "colloquial",
        "c3n",
        "盛碗虫（石）都会在什么战斗里登场？挑出列全了的那一项。",
    ),
    (
        "structure.rules.damage_order/exam/0",
        "colloquial",
        "reason",
        "一张基础伤害6的攻击：攻击者有4点力量、但处于虚弱；目标有易伤，还有3点格挡。没有别的修正，目标掉几点血？",
    ),
    (
        "character/defect/exam/0",
        "colloquial",
        "unit:点",
        "进阶8开局走进涅奥房间时，故障机器人当前有多少生命？",
    ),
    (
        "character/ironclad/exam/4",
        "dialogue",
        "unit:瓶",
        "我开了一局进阶3的铁甲战士，开局药水栏能同时放几瓶？",
    ),
    (
        "world/enemy/decimillipede_segment_back/exam/0",
        "colloquial",
        "c3na",
        f"{TM.segment_label('BACK')}会出现在什么战斗里？",
    ),
    (
        "world/enemy/shrinker_beetle/exam/0",
        "colloquial",
        "c5n",
        "缩小甲虫会在哪些战斗里出场？选出列全的一项。",
    ),
    (
        "character/regent/exam/2",
        "dialogue",
        "unit:金币",
        "我在进阶7新开了一局储君，涅奥还没给奖励。我现在身上有多少金币？",
    ),
    (
        "term/frail/exam/0",
        "colloquial",
        "bracket",
        "只考虑脆弱这一个修正，一张本来给15点格挡的牌，这次实际给多少格挡？",
    ),
    (
        "world/map/glory/exam/1",
        "colloquial",
        "unit:种",
        "第3幕荣耀里的普通、精英、首领遭遇全部列出来，一共是多少种？",
    ),
    (
        "world/enemy/toadpole/exam/0",
        "colloquial",
        "c3n",
        "蟾蜍蝌蚪会出现在哪种战斗里？",
    ),
    (
        "structure.rules.ethereal/exam/0",
        "dialogue",
        "short",
        "战斗还在继续，我手里有一张同时带虚无和保留的牌，这回合没打它，也没有其他效果。结束回合以后它会去哪？",
        {
            "accepted": ["消耗牌堆", "消耗堆", "被消耗", "消耗区"],
            "space": ["手牌", "弃牌堆", "消耗牌堆", "抽牌堆"],
        },
    ),
    (
        "term/eternal/exam/0",
        "colloquial",
        "c3n",
        "一张本来可以移除的基础牌，因为附魔得到了永恒，没有其他例外。它在主牌组里还能被移除或变化吗？",
    ),
    (
        "world/map/overgrowth/exam/0",
        "colloquial",
        "unit:种",
        "第1幕密林的普通战斗池和精英战斗池加起来有多少种遭遇？",
    ),
    (
        "afflictions/RINGING/exam/0",
        "dialogue",
        "c3n",
        "我中了昏眩，这回合已经打过1张牌。剩下两张：一张带昏眩，另一张因为已经有别的侵蚀所以没挂昏眩。能量足够、没有其他限制，哪张还能打？",
    ),
    ("world/enemy/wriggler/exam/0", "colloquial", "c3n", "扭动虫会在哪种战斗里出现？"),
    (
        "world/enemy/living_shield/exam/0",
        "colloquial",
        "c3na",
        "活体盾这个敌人在什么战斗里出现？",
    ),
    (
        "afflictions/BOUND/exam/0",
        "dialogue",
        "fill",
        "填空：魂缚锁链还在，我这回合已经打出过1张魂缚牌，没有其他限制，那么我还能再打出____张魂缚牌。",
    ),
    (
        "enchantments/SPIRAL/exam/0",
        "colloquial",
        "reason",
        "同一场战斗里，我手动把同一张涡旋牌打了3次。每次结算和所有重放期间战斗都在继续，也没有别的重放效果。这张牌的效果总共执行了几次？",
    ),
    (
        "enchantments/SOWN/exam/0",
        "dialogue",
        "unit:点",
        "我现在3点能量，第一次打出一张1费、带4层播种的牌（牌本身不改能量）。牌结算完战斗还在继续，没有其他效果。结算后我有几点能量？",
    ),
    (
        "character/ironclad/exam/0",
        "en_q_zh_a",
        "num_en",
        "On Ascension 8, how much current HP does the Ironclad have when entering Neow's room at the start of a run?",
    ),
    (
        "term/vulnerable/exam/0",
        "colloquial",
        "bracket",
        "只算易伤这一项修正，一次原本18点的攻击伤害，实际变成多少？",
    ),
    (
        "term/draw_cards_next_turn/exam/0",
        "dialogue",
        "unit:张",
        "平时每回合开始抽5张。我身上有3层下回合抽牌，牌堆够、手没满、也没其他修正。下回合开始一共抽几张？",
    ),
    (
        "world/rule/draw/exam/1",
        "colloquial",
        "reason",
        "进阶10第三幕要打两个首领，这两场首领按先后顺序排，一共有多少种不同的组合？",
    ),
    (
        "term/focus/exam/0",
        "colloquial",
        "unit:点",
        "新生成的玻璃球，我有3点集中、没有其他修正，激发时对每个敌人打多少伤害？",
    ),
    (
        "term/lightning/exam/0",
        "colloquial",
        "unit:点",
        "有4点集中、没有别的修正时，闪电球激发一次打多少伤害？",
    ),
]

# ---------------------------------------------------------------- 组装


def _full_id(prefix: str, suffix: str) -> str:
    return (
        suffix
        if suffix.startswith(("merged_v5/", "exam/", "structure", "mechanism/"))
        and prefix == ""
        else prefix + suffix
    )


def _gold_value(src: Record) -> Any:
    """选择题的金标选项文字；非选择题原样返回金标。"""
    if src.get("choices"):
        return src["choices"][src["answer"]]
    return src["answer"]


def _number_of(value: Any) -> int | None:
    if type(value) is int:
        return value
    if isinstance(value, str) and (
        m := re.fullmatch(r"\s*(-?\d+)\s*(?:点|只|张|层)?\s*", value)
    ):
        return int(m[1])
    return None


def make(
    src: Record, style: str, form: str, body: str, opts: Record, group: str
) -> B.Draft | None:
    rng = B.rng_for("manual", src["id"])
    language = "en" if style == "en_q_zh_a" else "zh"
    answer_language = (
        "en" if style == "zh_q_en_a" else ("any" if form == "num_en" else "zh")
    )
    gold_raw = _gold_value(src)
    choices = src.get("choices")
    if form.startswith("unit:"):
        value = _number_of(gold_raw)
        if value is None:
            return None
        spec, instr = B.a_unit(rng, form.split(":", 1)[1])
        return B.Draft(
            [src],
            group,
            style,
            "number_unit",
            body,
            value,
            spec,
            instr,
            language,
            answer_language,
        )
    if form in ("bracket", "reason", "fill", "num_en") or form.startswith("json:"):
        value = _number_of(gold_raw)
        if value is None:
            return None
        if form == "bracket":
            spec, instr = B.a_bracket(rng, {"kind": "number"}, "最终的数", "3")
        elif form == "reason":
            spec, instr = B.a_reason(rng, {"kind": "number"}, "最终的数（只写数字）")
            form = "reason_then"
        elif form == "fill":
            spec, instr = B.a_fill(rng)
            form = "fill_blank"
        elif form == "num_en":
            spec, instr = (
                {"kind": "number", "wrapper": "plain"},
                B.pick(rng, T.INSTR_EN_NUMBER),
            )
            form = "short_number"
        else:
            spec, instr = B.a_json(
                rng, {"kind": "number"}, form.split(":", 1)[1], "整数"
            )
            form = "json_custom"
        return B.Draft(
            [src],
            group,
            style,
            form,
            body,
            value,
            spec,
            instr,
            language,
            answer_language,
        )
    if form.startswith("yn"):
        if type(src["answer"]) is not bool:
            return None
        if form == "yn_en":
            spec, instr = B.a_yes_no(
                rng, ("yes", "no"), instr=B.pick(rng, T.INSTR_ZH_YES_NO_EN)
            )
        else:
            yes, no = form.split(":", 1)[1].split("/")
            spec, instr = B.a_yes_no(rng, (yes, no))
        return B.Draft(
            [src],
            group,
            style,
            "yes_no_words",
            body,
            src["answer"],
            spec,
            instr,
            language,
            answer_language,
        )
    if form in ("c5n", "c3n", "c3na", "c3"):
        if not choices:
            return None
        gold_text = choices[src["answer"]]
        others = [v for v in choices.values() if v != gold_text]
        k, none = {
            "c5n": (5, "extra"),
            "c3n": (3, "extra"),
            "c3na": (3, "answer"),
            "c3": (3, "no"),
        }[form]
        made = B.a_choice(rng, gold_text, others, k, none_mode=none)
        if not made:
            return None
        spec, instr, block, gold = made
        label = {
            "c5n": "choice5_none",
            "c3n": "choice3_none",
            "c3na": "choice3_none",
            "c3": "choice3",
        }[form]
        return B.Draft([src], group, style, label, body, gold, spec, instr, language, answer_language,
                       options_block=block, fact_spans=list(spec["options"].values()))  # fmt: skip
    if form == "short":
        spec, instr = B.a_short(rng, opts["accepted"], space=opts.get("space"))
        return B.Draft(
            [src],
            group,
            style,
            "short_text",
            body,
            opts["accepted"][0],
            spec,
            instr,
            language,
            answer_language,
        )
    if form == "set":
        answer = src["answer"]
        if not isinstance(answer, dict):
            return None
        gold = sorted(k for k, v in answer.items() if v is True)
        spec = {
            "kind": "set",
            "wrapper": "plain",
            "universe": list(answer),
            "empty_words": ["没有"],
            "order": gold,
        }
        return B.Draft(
            [src],
            group,
            style,
            "short_text",
            body,
            gold,
            spec,
            "",
            language,
            answer_language,
        )
    if form in ("kv", "jsonm"):
        answer = src["answer"]
        if not isinstance(answer, dict):
            return None
        names = opts.get("names") or opts.get("keys")
        assert names and len(names) == len(answer), src["id"]
        gold = dict(zip(names, answer.values(), strict=True))
        if form == "kv":
            spec, instr = B.a_kv(rng, names)
            if "words" in opts:
                spec["words"] = opts["words"]
            return B.Draft(
                [src],
                group,
                style,
                "kv_lines",
                body,
                gold,
                spec,
                instr,
                language,
                answer_language,
            )
        spec = {"kind": "multi", "wrapper": "json", "json_keys": names}
        keys_text = "、".join(f'"{n}"' for n in names)
        instr = B.pick(rng, (
            f"用一个 JSON 对象回复，键依次是 {keys_text}，值都写整数，不要别的内容。",
            f"请只回一个 JSON，包含 {keys_text} 这几个键，值为整数。",
        ))  # fmt: skip
        return B.Draft(
            [src],
            group,
            style,
            "json_custom",
            body,
            gold,
            spec,
            instr,
            language,
            answer_language,
        )
    raise ValueError(f"未知形式：{form}")


def drafts(by_id: dict[str, Record]) -> tuple[list[B.Draft], Record]:
    out: list[B.Draft] = []
    report: Record = {"missing": [], "skipped": []}
    tables = [
        (BOSS, BOSS_ITEMS, B.GROUP_BOSS),
        (MECH, MECH_ITEMS, B.GROUP_MECH),
        ("", PATCH_ITEMS, B.GROUP_MECH),
        (STRUCT, STRUCT_ITEMS, B.GROUP_RECALL),
    ]
    for prefix, table, group in tables:
        made = 0
        for entry in table:
            suffix, style, form, body = entry[:4]
            opts = entry[4] if len(entry) > 4 else {}
            sid = _full_id(prefix, suffix)
            src = by_id.get(sid)
            if src is None:
                report["missing"].append(sid)
                continue
            draft = make(src, style, form, body, opts, group)
            if draft is None:
                report["skipped"].append(sid)
                continue
            if form == "set":
                draft.instr = ""
            out.append(draft)
            made += 1
        report[group + ":" + (prefix or "patch")] = made
    return out, report
