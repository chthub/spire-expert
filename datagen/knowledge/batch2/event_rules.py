"""样例外41事件的中文事实，逐项以生产语句复核；不以数据库描述生成答案。

每个选项的最后一列是其数值、目标或时序对应的生产源码断言。
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

# id -> (额外条件, 随机/顺序规则, [(动作, 中文选项, 效果, 源码语义锚点)])
RULES: dict[str, tuple[str, str, list[tuple[str, str, str, tuple[str, ...]]]]] = {
    "AMALGAMATOR": (
        "牌组至少有2张可移除的基础打击和2张可移除的基础防御。",
        "合成时选择2张相应基础牌；先移除，再添加究极牌。",
        [
            (
                "combine_strikes",
                "合并打击",
                "移除2张基础打击，获得1张究极打击。",
                ("const PICKS: usize = 2", "CardTag::Strike", "CardId::UltimateStrike"),
            ),
            (
                "combine_defends",
                "合并防御",
                "移除2张基础防御，获得1张究极防御。",
                ("CardTag::Defend", "CardId::UltimateDefend"),
            ),
        ],
    ),
    "AROMA_OF_CHAOS": (
        "",
        "变化后的牌从角色卡池随机产生；升级由玩家选择目标。",
        [
            (
                "let_go",
                "放任",
                "选择1张可变化的牌，将它变化。",
                ("PendingDeckTransform", "roll_transform_replacement_event_stream"),
            ),
            (
                "maintain_control",
                "维持控制",
                "选择1张可升级的牌升级。",
                ("state.upgrade_random_cards(1)",),
            ),
        ],
    ),
    "BATTLEWORN_DUMMY": (
        "",
        "战斗结束且取得完整胜利后，才发放所选难度的事件奖励。",
        [
            (
                "setting_1",
                "低档设置",
                "与第一档训练假人战斗，完整胜利后获得1瓶随机药水。",
                (
                    "BattlewornDummySetting::Setting1",
                    "roll_event_potion_full_pool",
                    "if !clean_victory",
                ),
            ),
            (
                "setting_2",
                "中档设置",
                "与第二档训练假人战斗，完整胜利后随机升级最多2张牌。",
                (
                    "BattlewornDummySetting::Setting2",
                    "upgrade_random_cards_stable_with_rng(2",
                ),
            ),
            (
                "setting_3",
                "高档设置",
                "与第三档训练假人战斗，完整胜利后获得1件随机遗物。",
                ("BattlewornDummySetting::Setting3", "pop_relic_from_grab_bag"),
            ),
        ],
    ),
    "COLORFUL_PHILOSOPHERS": (
        "",
        "从另外4个角色中随机保留3位哲学家；每位依次提供普通、罕见、稀有各1组角色牌奖励，每组3选1。",
        [
            (
                role,
                label,
                f"依次从{label}的普通、罕见、稀有牌奖励中各选1张，每组有3张候选。",
                (
                    f"CharacterId::{variant}",
                    "COLORFUL_PHILOSOPHERS_CARDS: usize = 3",
                    "[CardRarity::Common, CardRarity::Uncommon, CardRarity::Rare]",
                ),
            )
            for role, label, variant in [
                ("necrobinder", "亡灵契约师", "Necrobinder"),
                ("ironclad", "铁甲战士", "Ironclad"),
                ("regent", "储君", "Regent"),
                ("silent", "静默猎手", "Silent"),
                ("defect", "故障机器人", "Defect"),
            ]
        ],
    ),
    "CRYSTAL_SPHERE": (
        "第二幕或第三幕，至少100金币。",
        "付费价格随机为51至99金币。占卜次数分别为3次和6次。",
        [
            (
                "pay",
                "揭晓未来",
                "支付显示的51至99金币，获得3次占卜机会。",
                (
                    "CRYSTAL_SPHERE_BASE_COST: i32 = 50",
                    "next_int_exclusive(1, 50)",
                    "UNCOVER_DIVINATIONS: u32 = 3",
                ),
            ),
            (
                "debt",
                "分期付款",
                "获得债务诅咒，获得6次占卜机会。",
                ("CardId::Debt", "PAYMENT_PLAN_DIVINATIONS: u32 = 6"),
            ),
        ],
    ),
    "DARV": (
        "作为先古提供遗物选择。",
        "从可用遗物组中抽取并洗牌后提供3项；第三项有一半概率被尘封魔典替换。灵体外质和添水只在第二幕候选组，贤者之石和天鹅绒颈圈只在第三幕候选组。",
        [
            (
                f"relic_{i}",
                f"第{i}件遗物",
                "获得该项展示的遗物。",
                (
                    "state.grant_event_relic(relic)",
                    "[source[0], source[1], RelicId::DustyTome]",
                    "if rng.next_bool()",
                ),
            )
            for i in (1, 2, 3)
        ],
    ),
    "DENSE_VEGETATION": (
        "",
        "赶路的金币在61至99之间随机产生；休息回复量按生命上限的30%向下取整，再应用休息回复修正。",
        [
            (
                "trudge_on",
                "继续赶路",
                "失去8点生命，获得61至99金币。",
                (
                    "TRUDGE_DAMAGE: i32 = 8",
                    "rng.next_int(61, 99)",
                    "state.gain_gold(gold)",
                ),
            ),
            (
                "rest",
                "休息",
                "按生命上限的30%回复生命，随后与蠕虫战斗。",
                (
                    "HEAL_PCT_NUM: i32 = 3",
                    "HEAL_PCT_DEN: i32 = 10",
                    "state.event_state.page = 1",
                ),
            ),
            (
                "fight",
                "迎战",
                "与蠕虫战斗。",
                ("EventEncounter::DenseVegetation", "EventCombatRequest::no_resume"),
            ),
        ],
    ),
    "DOLL_ROOM": (
        "只在第二幕出现。",
        "玩偶池为风的女儿、抱抱先生和宾邦。仔细查看提供全部3件；花些时间随机提供其中2件。",
        [
            (
                "random",
                "随手拿一个",
                "随机获得玩偶池中的1件遗物。",
                (
                    "DOLL_ROOM_DOLLS.len()",
                    "doll_room_grant(state, DOLL_ROOM_DOLLS[idx].0)",
                ),
            ),
            (
                "take_time",
                "花些时间",
                "失去5点生命，从随机展示的2件玩偶遗物中选1件。",
                (
                    "DOLL_ROOM_TAKE_TIME_DAMAGE: i32 = 5",
                    "DOLL_ROOM_TAKE_TIME_DAMAGE, 2",
                ),
            ),
            (
                "examine",
                "仔细查看",
                "失去15点生命，从3件玩偶遗物中选1件。",
                ("DOLL_ROOM_EXAMINE_DAMAGE: i32 = 15", "DOLL_ROOM_EXAMINE_DAMAGE, 3"),
            ),
            (
                "doll_daughter",
                "风的女儿",
                "获得风的女儿。",
                ("doll_room_grant(state, RelicId::DaughterOfTheWind)",),
            ),
            (
                "doll_mr_struggles",
                "抱抱先生",
                "获得抱抱先生。",
                ("doll_room_grant(state, RelicId::MrStruggles)",),
            ),
            (
                "doll_bingbong",
                "宾邦",
                "获得宾邦。",
                ("doll_room_grant(state, RelicId::BingBong)",),
            ),
        ],
    ),
    "DOORS_OF_LIGHT_AND_DARK": (
        "",
        "光门随机选择可升级的牌；暗门让玩家选择删除目标。",
        [
            (
                "light",
                "光门",
                "随机升级最多2张牌。",
                ("upgrade_random_cards_stable_with_rng(2",),
            ),
            ("dark", "暗门", "删除1张牌。", ("Reward::RemoveCard { count: 1 }",)),
        ],
    ),
    "ENDLESS_CONVEYOR": (
        "至少120金币；拿取时至少需要40金币。",
        "每第5道固定是海洋混混沙拉；其余菜按当前候选的权重随机出现，避开上一道。鱼子酱和蚌肉卷各权重6，香辣薄脆、果冻肝、炸鳗鱼和可疑调味料各3，金色异鱼为1。药水栏有空位才加入可疑调味料，受伤才加入蚌肉卷，第3道起金色异鱼才可能入池。",
        [
            (
                "grab",
                "拿取当前菜品",
                "通常支付40金币：鱼子酱增加4点生命上限；蚌肉卷回复10点生命；香辣薄脆随机升级1张牌；果冻肝变化1张牌；炸鳗鱼添加1张随机无色牌；可疑调味料给1瓶随机药水；海洋混混沙拉添加1张疯狂进食。金色异鱼改为获得75金币。",
                (
                    "GRAB_COST: i32 = 40",
                    "CAVIAR_MAX_HP: i32 = 4",
                    "CLAM_ROLL_HEAL: i32 = 10",
                    "GOLDEN_FYSH_GOLD: i32 = 75",
                    "belt.num_grabs % 5 == 0",
                ),
            ),
            (
                "observe",
                "观察厨师",
                "在拿取菜品前结束用餐，随机升级1张可升级的牌。",
                (
                    "state.master_deck[upgradable[pick]].upgrade_for",
                    "if state.event_state.page == 0",
                ),
            ),
            (
                "leave",
                "离开",
                "拿取菜品后结束用餐。",
                ('EventOutcome::finished("Left the conveyor.")',),
            ),
        ],
    ),
    "FIELD_OF_MAN_SIZED_HOLES": (
        "牌组至少有1张可接受附魔的牌：可打出、费用固定、未附魔，且不是状态、诅咒或任务牌。",
        "先完成移除，再加入诅咒；进入洞穴由玩家选附魔目标。",
        [
            (
                "resist",
                "抵抗",
                "移除2张牌，之后获得1张凡庸诅咒。",
                (
                    "state.pending_deck_removals += 2",
                    "CardId::Normality",
                    "pending_post_removal_cards",
                ),
            ),
            (
                "enter",
                "进入自己的洞穴",
                "选择1张合格牌，施加1层完美契合附魔。",
                ("EnchantmentId::PerfectFit", "amount: 1", "field_of_man_can_enchant"),
            ),
        ],
    ),
    "GRAVE_OF_THE_FORGOTTEN": (
        "牌组至少有1张带消耗、可打出、未附魔且非任务牌的牌，可接受灵魂之力附魔。",
        "面对过去先加入腐朽，再选择附魔目标。",
        [
            (
                "confront",
                "面对过去",
                "获得1张腐朽诅咒，并给1张合格牌添加1层灵魂之力。",
                ("CardId::Decay", "EnchantmentId::SoulsPower", "amount: 1"),
            ),
            (
                "accept",
                "接受",
                "获得遗忘之魂遗物。",
                ("state.offer_relic_rewards(RelicId::ForgottenSoul, 1)",),
            ),
        ],
    ),
    "JUNGLE_MAZE_ADVENTURE": (
        "",
        "独行金币以150为基准，结伴以50为基准，各自随机上下浮动至多15点，按小数结果结算并取整。",
        [
            (
                "solo",
                "独自冒险",
                "失去18点生命，获得135至165金币。",
                (
                    "SOLO_DAMAGE: i32 = 18",
                    "SOLO_GOLD_BASE: i128 = 150",
                    "rng.next_float_range(-15.0, 15.0)",
                ),
            ),
            (
                "join",
                "结伴",
                "获得35至65金币。",
                ("JOIN_GOLD_BASE: i128 = 50", "state.gain_gold_decimal(numer, denom)"),
            ),
        ],
    ),
    "LUMINOUS_CHOIR": (
        "至少149金币；进贡须能支付本次显示的价格。",
        "进贡价格为149减去随机的0至49，即100至149金币；得到的遗物随机。",
        [
            (
                "reach",
                "伸入血肉",
                "删除2张牌，再获得1张孢子心灵诅咒。",
                ("state.pending_deck_removals += 2", "CardId::SporeMind"),
            ),
            (
                "tribute",
                "进贡",
                "支付显示的100至149金币，获得1件随机遗物。",
                (
                    "TRIBUTE_BASE_COST: i32 = 149",
                    "rng.next_int_exclusive(0, 50)",
                    "state.grant_event_relic(relic)",
                ),
            ),
        ],
    ),
    "MORPHIC_GROVE": (
        "至少100金币，牌组至少2张牌。",
        "玩家选择2张牌变化，替代牌随机产生。",
        [
            (
                "group",
                "融入群体",
                "失去全部金币，选择2张牌变化。",
                (
                    "state.gold = 0",
                    "MORPHIC_GROVE_TRANSFORM_COUNT: usize = 2",
                    "transform_from_deck",
                ),
            ),
            (
                "loner",
                "独行",
                "增加5点生命上限，同时恢复5点当前生命。",
                ("MORPHIC_GROVE_LONER_MAX_HP: i32 = 5", "state.gain_max_hp"),
            ),
        ],
    ),
    "NEOW": (
        "第一幕开局的先古。",
        "提供2件正面遗物和1件带代价的遗物，选择其中1件。",
        [
            (
                "positive_1",
                "第一件正面遗物",
                "获得第一项展示的正面遗物。",
                ("o.positive_1", "grant_neow_relic(state, relic)"),
            ),
            (
                "positive_2",
                "第二件正面遗物",
                "获得第二项展示的正面遗物。",
                ("o.positive_2", "grant_neow_relic(state, relic)"),
            ),
            (
                "cursed",
                "带代价的遗物",
                "获得第三项展示的带代价遗物。",
                ("o.cursed", "grant_neow_relic(state, relic)"),
            ),
        ],
    ),
    "NONUPEIPE": (
        "第三幕的先古。",
        "从展示的3件遗物中选择1件。",
        [
            (
                "relic_1",
                "赐福鹿角",
                "获得赐福鹿角。",
                ("RelicReward::new(RelicId::BlessedAntler)",),
            ),
            (
                "relic_2",
                "艳丽围巾",
                "获得艳丽围巾。",
                ("RelicReward::new(RelicId::BrilliantScarf)",),
            ),
            (
                "relic_3",
                "娇嫩蕨草",
                "获得娇嫩蕨草。",
                ("RelicReward::new(RelicId::DelicateFrond)",),
            ),
        ],
    ),
    "OROBAS": (
        "第二幕的先古。",
        "从展示的3件遗物中选择1件。",
        [
            (
                "relic_1",
                "放电异虾",
                "获得放电异虾。",
                ("RelicReward::new(RelicId::ElectricShrymp)",),
            ),
            (
                "relic_2",
                "炼金箱",
                "获得炼金箱。",
                ("RelicReward::new(RelicId::AlchemicalCoffer)",),
            ),
            (
                "relic_3",
                "欧洛巴斯之触",
                "获得欧洛巴斯之触。",
                ("RelicReward::new(RelicId::TouchOfOrobas)",),
            ),
        ],
    ),
    "PAEL": (
        "第二幕的先古。",
        "从展示的3件遗物中选择1件。",
        [
            (
                "relic_1",
                "佩尔之肉",
                "获得佩尔之肉。",
                ("RelicReward::new(RelicId::PaelsFlesh)",),
            ),
            (
                "relic_2",
                "佩尔之翼",
                "获得佩尔之翼。",
                ("RelicReward::new(RelicId::PaelsWing)",),
            ),
            (
                "relic_3",
                "佩尔之眼",
                "获得佩尔之眼。",
                ("RelicReward::new(RelicId::PaelsEye)",),
            ),
        ],
    ),
    "POTION_COURIER": (
        "第二幕或第三幕。",
        "搜刮从角色与共享池的罕见药水中随机抽取；保留药水需要空栏位。",
        [
            (
                "grab",
                "拿走药水",
                "获得3瓶恶臭药水。",
                ("POTION_COURIER_FOUL_POTIONS: usize = 3", "PotionKind::FoulPotion"),
            ),
            (
                "ransack",
                "搜刮",
                "获得1瓶随机罕见药水。",
                ("roll_event_potion_full_pool_uncommon",),
            ),
        ],
    ),
    "RANWID_THE_ELDER": (
        "第二幕或第三幕；至少100金币、1瓶药水和1件可交易遗物。",
        "药水和遗物交换指定的赠送目标随机选定，得到的遗物也随机。",
        [
            (
                "potion",
                "赠送药水",
                "交出指定的1瓶药水，获得1件随机遗物。",
                (
                    "state.remove_potion_from_belt(idx)",
                    "ranwid_grant_front_relic(state, rng.as_mut())",
                ),
            ),
            (
                "gold",
                "赠送金币",
                "支付100金币，获得1件随机遗物。",
                (
                    "RANWID_GOLD_COST: i32 = 100",
                    "state.gold.saturating_sub(RANWID_GOLD_COST)",
                ),
            ),
            (
                "relic",
                "赠送遗物",
                "交出指定的1件可交易遗物，获得2件随机遗物。",
                ("state.lose_relic(id)", "for _ in 0..2"),
            ),
        ],
    ),
    "REFLECTIONS": (
        "",
        "先随机降级最多2张已升级牌，再从此时可升级的牌中随机升级最多4张，因此刚降级的牌可能再次升级。",
        [
            (
                "touch",
                "触碰镜面",
                "随机降级最多2张牌，然后随机升级最多4张牌。",
                (
                    "for _ in 0..2",
                    "downgrade_for(version)",
                    "for _ in 0..4",
                    "upgrade_for(version)",
                ),
            ),
            (
                "shatter",
                "打碎镜面",
                "复制整副牌组，保留升级及实例属性，再添加1张霉运诅咒。",
                ("state.master_deck[..original_len].to_vec()", "CardId::BadLuck"),
            ),
        ],
    ),
    "RELIC_TRADER": (
        "第二幕或第三幕，至少5件可交易遗物；初始、先古和事件等不可交易遗物不计入门槛。",
        "随机展示最多3件可交易的自有遗物及对应替换遗物，选择一组交易。",
        [
            (
                f"trade_{i}",
                f"第{i + 1}组交易",
                "失去该组展示的自有遗物，获得对应的新遗物。",
                (
                    "valid.truncate(RELIC_TRADER_TRADE_COUNT)",
                    "RELIC_TRADER_TRADE_COUNT: usize = 3",
                    "state.lose_relic(given)",
                    "state.grant_event_relic(taken)",
                ),
            )
            for i in range(3)
        ],
    ),
    "ROUND_TEA_PARTY": (
        "当前生命至少12点。",
        "挑起争斗后进入继续争斗页面，再支付生命代价领取随机遗物。",
        [
            (
                "enjoy_tea",
                "享用茶水",
                "恢复至生命上限，获得王室猛毒。",
                ("state.heal(missing)", "RelicId::RoyalPoison"),
            ),
            (
                "pick_fight",
                "挑起争斗",
                "进入争斗的下一页。",
                ("state.event_state.page = 1",),
            ),
            (
                "continue_fight",
                "继续争斗",
                "失去11点生命，获得1件随机遗物。",
                (
                    "ROUND_TEA_PARTY_FIGHT_DAMAGE: i32 = 11",
                    "state.grant_event_relic(id)",
                ),
            ),
        ],
    ),
    "SELF_HELP_BOOK": (
        "各阅读选项需要对应类型的合格牌：可打出、未附魔、非任务牌；灵巧还要求该牌能获得格挡。",
        "玩家选择附魔目标；只有1张合格牌时自动处理。",
        [
            (
                "read_back",
                "阅读封底",
                "给1张合格攻击牌添加2层锋利。",
                (
                    "EnchantmentId::Sharp",
                    "CardType::Attack",
                    "SELF_HELP_BOOK_ENCHANT_AMOUNT: i32 = 2",
                ),
            ),
            (
                "read_passage",
                "阅读段落",
                "给1张合格技能牌添加2层灵巧。",
                (
                    "EnchantmentId::Nimble",
                    "CardType::Skill",
                    "c.gains_block_for(version)",
                ),
            ),
            (
                "read_entire",
                "读完整本书",
                "给1张合格能力牌添加2层迅速。",
                ("EnchantmentId::Swift", "CardType::Power"),
            ),
        ],
    ),
    "SLIPPERY_BRIDGE": (
        "已通过楼层数大于6，牌组至少1张牌。",
        "最初优先从可移除的非基础牌中随机选待丢失牌；抓紧后优先换成不同名称、且此前未跳过的牌。",
        [
            (
                "overcome",
                "跨过去",
                "永久移除当前展示的牌。",
                ("state.master_deck.remove(idx)",),
            ),
            (
                "hold_on",
                "抓紧",
                "第一次失去3点生命，之后每次多失去1点生命，并重新选择待丢失的牌。",
                (
                    "SLIPPERY_BRIDGE_BASE_DAMAGE: i32 = 3",
                    "i32::from(state.event_state.page)",
                    "state.event_state.page.saturating_add(1)",
                ),
            ),
        ],
    ),
    "STONE_OF_ALL_TIME": (
        "只在第二幕出现，至少持有1瓶药水；推动需要可接受附魔的攻击牌。",
        "抬起随机消耗1瓶已有药水。附魔目标由玩家选择。",
        [
            (
                "lift",
                "抬起",
                "随机失去1瓶药水，增加10点生命上限，同时恢复10点当前生命。",
                ("state.remove_potion_from_belt(idx)", "STONE_LIFT_MAX_HP: i32 = 10"),
            ),
            (
                "push",
                "推动",
                "失去6点生命，给1张合格攻击牌添加8层活力。",
                (
                    "STONE_PUSH_DAMAGE: i32 = 6",
                    "STONE_PUSH_VIGOROUS: i32 = 8",
                    "type_restriction: Some(CardType::Attack)",
                ),
            ),
        ],
    ),
    "SYMBIOTE": (
        "第二幕或第三幕；靠近需要可打出、未附魔、非任务的攻击牌，变动费用攻击牌也合格。",
        "变化后的牌随机产生；目标由玩家选择。",
        [
            (
                "approach",
                "靠近",
                "给1张合格攻击牌添加1层腐化附魔。",
                ("EnchantmentId::Corrupted", "amount: 1", "CardType::Attack"),
            ),
            (
                "kill_fire",
                "用火烧死",
                "选择1张可变化的牌，将它变化。",
                ("PendingDeckTransform", "roll_transform_replacement_event_stream"),
            ),
        ],
    ),
    "TABLET_OF_TRUTH": (
        "",
        "最多解读5次：前4次生命上限代价为3、6、12、24，第5次代价为当时生命上限减1；前4次各随机升级1张，第5次升级全部可升级牌。",
        [
            (
                "decipher",
                "解读",
                "支付本次生命上限代价并升级牌；前4次各随机升级1张，第5次升级全部可升级牌。",
                (
                    "FIRST_DECIPHER_COST: i32 = 3",
                    "6, 12, 24",
                    "TABLET_OF_TRUTH_MAX_DECIPHERS: u8 = 5",
                    "state.max_hp - 1",
                ),
            ),
            (
                "smash",
                "砸碎",
                "最初页面可以砸碎石板，回复20点生命。",
                ("TABLET_OF_TRUTH_SMASH_HEAL: i32 = 20", "if page == 0"),
            ),
            (
                "give_up",
                "放弃",
                "开始解读后可以结束阅读。",
                ('EventOutcome::finished("Left the tablet unfinished.")',),
            ),
        ],
    ),
    "TANX": (
        "第三幕的先古。",
        "从展示的3件武器遗物中选择1件。",
        [
            (
                "weapon_1",
                "利爪",
                "获得利爪。",
                ("TANX_WEAPON_1: RelicId = RelicId::Claws",),
            ),
            (
                "weapon_2",
                "十字弓",
                "获得十字弓。",
                ("TANX_WEAPON_2: RelicId = RelicId::Crossbow",),
            ),
            (
                "weapon_3",
                "铁棒",
                "获得铁棒。",
                ("TANX_WEAPON_3: RelicId = RelicId::IronClub",),
            ),
        ],
    ),
    "TEZCATARA": (
        "第二幕的先古。",
        "第一项随牌组变化：有基础打击时为营养汤，否则为烫嘴可可。",
        [
            (
                "comfort_1",
                "营养汤或烫嘴可可",
                "有基础打击时获得营养汤，否则获得烫嘴可可。",
                (
                    "tezcatara_deck_has_basic_strike(state)",
                    "RelicId::NutritiousSoup",
                    "RelicId::VeryHotCocoa",
                ),
            ),
            (
                "comfort_2",
                "大～抱抱",
                "获得大～抱抱。",
                ("TEZCATARA_COMFORT_2: RelicId = RelicId::BiiigHug",),
            ),
            (
                "comfort_3",
                "黄金罗盘",
                "获得黄金罗盘。",
                ("TEZCATARA_COMFORT_3: RelicId = RelicId::GoldenCompass",),
            ),
        ],
    ),
    "THE_ARCHITECT": (
        "不从随机事件池抽取。",
        "",
        [
            (
                "proceed",
                "前进",
                "结束与建筑师的会面。",
                (
                    "fn the_architect_proceed(_state: &mut RunState)",
                    'EventOutcome::finished("The Architect emerges.")',
                ),
            )
        ],
    ),
    "THE_FUTURE_OF_POTIONS": (
        "至少持有2瓶药水。",
        "普通或衍生药水换普通牌，罕见药水换罕见牌，稀有或事件药水换稀有牌；普通牌奖励随机为攻击或技能，其余还可能为能力。",
        [
            (
                f"trade_{i}",
                f"交换第{i + 1}瓶药水",
                "交出对应药水，从最多3张同一类型、相应稀有度且已升级的角色牌中选择1张。",
                (
                    "state.remove_potion_from_belt(slot)",
                    "for _ in 0..3",
                    "card.upgrade_for(version)",
                    "pool.remove(idx)",
                ),
            )
            for i in range(3)
        ],
    ),
    "THE_LANTERN_KEY": (
        "",
        "保留钥匙会先进入战斗页面；战斗胜利奖励包含灯火钥匙卡牌。",
        [
            (
                "return_key",
                "归还钥匙",
                "获得100金币。",
                ("THE_LANTERN_KEY_RETURN_GOLD: i32 = 100", "state.gain_gold"),
            ),
            (
                "keep_key",
                "保留钥匙",
                "留下钥匙，随后与神秘骑士战斗，胜利后领取灯火钥匙。",
                (
                    "state.event_state.page = 1",
                    "EventEncounter::MysteriousKnight",
                    "CardId::LanternKey",
                ),
            ),
            (
                "fight",
                "战斗",
                "与神秘骑士战斗，胜利后领取灯火钥匙。",
                ("EventEncounter::MysteriousKnight", "CardId::LanternKey"),
            ),
        ],
    ),
    "THIS_OR_THAT": (
        "",
        "朴素奖励随机为41至68金币；华丽奖励的遗物随机产生。",
        [
            (
                "plain",
                "朴素",
                "失去6点生命，获得41至68金币。",
                (
                    "THIS_OR_THAT_PLAIN_DAMAGE: i32 = 6",
                    "rng.next_int_exclusive(41, 69)",
                ),
            ),
            (
                "ornate",
                "华丽",
                "获得1件随机遗物，并添加1张笨拙诅咒。",
                ("state.obtain_relic(id)", "CardId::Clumsy"),
            ),
        ],
    ),
    "TINKER_TIME": (
        "",
        "从攻击、技能、能力中随机提供2种牌型；选定牌型后，从对应3种附加效果中随机提供2种，选1种制作疯狂科学。",
        [
            (
                "choose_card_type",
                "修修补补",
                "进入牌型选择，再选择附加效果，获得1张相应变体的疯狂科学。",
                (
                    "state.event_state.scratch = vec![tt_type_code(types[0]), tt_type_code(types[1])]",
                    "EventEffect::AddCardToDeck(card)",
                    "set_mad_science_variant",
                ),
            ),
            (
                "attack",
                "攻击牌型",
                "选择攻击牌型，接着从削弱、暴力、扼杀中随机提供的2项附加效果里选1项。",
                (
                    "TinkerTimeRider::Sapping",
                    "TinkerTimeRider::Violence",
                    "TinkerTimeRider::Choking",
                ),
            ),
            (
                "skill",
                "技能牌型",
                "选择技能牌型，接着从充能、智慧、混沌中随机提供的2项附加效果里选1项。",
                (
                    "TinkerTimeRider::Energized",
                    "TinkerTimeRider::Wisdom",
                    "TinkerTimeRider::Chaos",
                ),
            ),
            (
                "power",
                "能力牌型",
                "选择能力牌型，接着从专长、好奇、精进中随机提供的2项附加效果里选1项。",
                (
                    "TinkerTimeRider::Expertise",
                    "TinkerTimeRider::Curious",
                    "TinkerTimeRider::Improvement",
                ),
            ),
        ],
    ),
    "TRASH_HEAP": (
        "当前生命大于5点。",
        "钻入的遗物从黑石护符、捕梦网、手钻、巨口储蓄罐、发条靴中随机选取；抓取从固定10张牌中随机添加1张。",
        [
            (
                "dive_in",
                "钻进去",
                "失去8点生命，获得固定候选池中的1件随机遗物。",
                ("state.lose_hp(8)", "state.obtain_relic(TRASH_HEAP_RELICS[idx])"),
            ),
            (
                "grab",
                "抓取",
                "获得100金币，并从固定候选池随机添加1张牌。",
                (
                    "state.gain_gold(100)",
                    "TRASH_HEAP_CARDS[idx]",
                    "add_card_to_deck_with_hooks",
                ),
            ),
        ],
    ),
    "VAKUU": (
        "第三幕的先古。",
        "从展示的3件遗物中选择1件。",
        [
            (
                "relic_1",
                "血染玫瑰",
                "获得血染玫瑰。",
                ("VAKUU_RELIC_1: RelicId = RelicId::BloodSoakedRose",),
            ),
            (
                "relic_2",
                "腌制活雾",
                "获得腌制活雾。",
                ("VAKUU_RELIC_2: RelicId = RelicId::PreservedFog",),
            ),
            (
                "relic_3",
                "选择悖论",
                "获得选择悖论。",
                ("VAKUU_RELIC_3: RelicId = RelicId::ChoicesParadox",),
            ),
        ],
    ),
    "WAR_HISTORIAN_REPY": (
        "持有灯火钥匙时，后续随机事件可转为与付袭相遇。",
        "第一把钥匙打开笼子或箱子；若仍有钥匙，下一页可打开另一处并消耗剩余钥匙。",
        [
            (
                "unlock_cage",
                "打开笼子",
                "消耗1张灯火钥匙，获得历史课。",
                (
                    "war_historian_remove_first_lantern_key(state)",
                    "state.grant_event_relic(RelicId::HistoryCourse)",
                ),
            ),
            (
                "unlock_chest",
                "打开箱子",
                "消耗1张灯火钥匙，获得2瓶随机药水和2件随机遗物。",
                (
                    "WAR_HISTORIAN_CHEST_POTIONS: usize = 2",
                    "WAR_HISTORIAN_CHEST_RELICS: usize = 2",
                    "war_historian_remove_first_lantern_key(state)",
                ),
            ),
            (
                "second_unlock_chest",
                "再打开箱子",
                "消耗剩余灯火钥匙，获得2瓶随机药水和2件随机遗物。",
                (
                    "war_historian_remove_all_lantern_keys(state)",
                    "war_historian_unlock_chest(state)",
                ),
            ),
            (
                "second_unlock_cage",
                "再打开笼子",
                "消耗剩余灯火钥匙，获得历史课。",
                (
                    "war_historian_remove_all_lantern_keys(state)",
                    "war_historian_unlock_cage(state)",
                ),
            ),
        ],
    ),
    "WHISPERING_HOLLOW": (
        "至少44金币。",
        "支付价格在26至44金币之间随机产生；拥抱的变化目标由玩家选择，变化完成后扣除生命。",
        [
            (
                "gold",
                "付钱",
                "支付显示的26至44金币，获得2瓶随机药水。",
                (
                    "WHISPERING_GOLD_BASE: i32 = 35",
                    "WHISPERING_GOLD_VARIANCE: i32 = 9",
                    "WHISPERING_POTION_COUNT: usize = 2",
                ),
            ),
            (
                "hug",
                "拥抱",
                "选择1张牌变化，完成后失去9点生命。",
                (
                    "WHISPERING_HUG_DAMAGE: i32 = 9",
                    "post_hp_loss: WHISPERING_HUG_DAMAGE",
                ),
            ),
        ],
    ),
    "ZEN_WEAVER": (
        "至少125金币；情绪觉察需125金币，蜘蛛针灸需250金币。",
        "先选择移除目标并完成移除，再扣除相应金币。",
        [
            (
                "breathing",
                "呼吸技巧",
                "支付50金币，获得2张开悟。",
                (
                    "ZEN_WEAVER_BREATHING_COST: i32 = 50",
                    "(ZEN_WEAVER_BREATHING_COST, 2)",
                    "CardId::Enlightenment",
                ),
            ),
            (
                "emotional",
                "情绪觉察",
                "支付125金币，移除1张牌。",
                ("ZEN_WEAVER_EMOTIONAL_COST: i32 = 125", "zen_weaver_remove(state, 1)"),
            ),
            (
                "acupuncture",
                "蜘蛛针灸",
                "支付250金币，移除2张牌。",
                (
                    "ZEN_WEAVER_ACUPUNCTURE_COST: i32 = 250",
                    "zen_weaver_remove(state, 2)",
                ),
            ),
        ],
    ),
}


for _id, _label, _kind, _variant in (
    ("sapping", "削弱", "攻击", "Sapping"),
    ("violence", "暴力", "攻击", "Violence"),
    ("choking", "扼杀", "攻击", "Choking"),
    ("energized", "充能", "技能", "Energized"),
    ("wisdom", "智慧", "技能", "Wisdom"),
    ("chaos", "混沌", "技能", "Chaos"),
    ("expertise", "专长", "能力", "Expertise"),
    ("curious", "好奇", "能力", "Curious"),
    ("improvement", "精进", "能力", "Improvement"),
):
    RULES["TINKER_TIME"][2].append(
        (
            _id,
            _label,
            f"制作带{_label}附加效果的{_kind}型疯狂科学，并加入牌组。",
            (
                f"tinker_time_grant(TinkerTimeRider::{_variant})",
                "EventEffect::AddCardToDeck(card)",
            ),
        )
    )


@lru_cache(maxsize=1)
def as_records() -> dict[str, dict[str, Any]]:
    records = {
        ident: {
            "condition": condition,
            "random_rule": random_rule,
            "choices": [
                {
                    "option_id": option,
                    "label": label,
                    "effect": effect,
                    "anchors": list(anchors),
                }
                for option, label, effect, anchors in choices
            ],
        }
        for ident, (condition, random_rule, choices) in RULES.items()
    }
    from datagen.knowledge.batch2.event_ancients import augment_rules

    augment_rules(records)
    return records
