"""正常先古候选使用 boss_ancient_offers，不能把 EventSpec 回退的3件遗物当成全集。"""

from __future__ import annotations

from typing import Any

from sim.descriptions import Descriptions

POOLS = {
    "NONUPEIPE": (
        "roll_nonupeipe",
        "BlessedAntler BrilliantScarf DelicateFrond DiamondDiadem FurCoat Glitter JewelryBox LoomingFruit SignetRing BeautifulBracelet",
        "基础9件候选中洗牌取3件；有至少4张可接受迅速附魔的牌时，加入美丽手镯。",
    ),
    "TANX": (
        "roll_tanx",
        "Claws Crossbow IronClub MeatCleaver Sai SpikedGauntlets TanxsWhistle ThrowingAxe WarHammer TriBoomerang",
        "基础9件武器中洗牌取3件；至少3张牌能接受本能附魔时，加入三重回旋镖。",
    ),
    "VAKUU": (
        "roll_vakuu",
        "BloodSoakedRose WhisperingEarring Fiddle PreservedFog SereTalon DistinguishedCape ChoicesParadox MusicBox LordsParasol JeweledMask",
        "三组分别洗牌取首件：第一组为血染玫瑰、低语耳环、小提琴；第二组为腌制活雾、枯萎之爪、华贵披风；第三组为选择悖论、音乐盒、领主阳伞、宝石面具。",
    ),
    "TEZCATARA": (
        "roll_tezcatara",
        "VeryHotCocoa YummyCookie NutritiousSoup BiiigHug Storybook ToastyMittens GoldenCompass PumpkinCandle ToyBox SealOfGold",
        "三组各随机提供1件：第一组为烫嘴可可、美味饼干，有基础打击时追加营养汤；第二组为大～抱抱、故事书、暖手套；第三组为黄金罗盘、南瓜蜡烛、玩具箱、黄金印。",
    ),
    "PAEL": (
        "roll_pael",
        "PaelsFlesh PaelsHorn PaelsTears PaelsWing PaelsClaw PaelsTooth PaelsGrowth PaelsEye PaelsBlood PaelsLegion",
        "第一组从佩尔之肉、佩尔之角、佩尔之泪中选1件。第二组有佩尔之翼，至少3张牌可接受黏液附魔时加入佩尔之爪，至少5张可移除牌时加入佩尔之牙；将这些候选各复制一份，再加入佩尔之生长后随机选1件。第三组从佩尔之眼、佩尔之血中抽取，没有事件宠物时追加佩尔军团。",
    ),
    "OROBAS": (
        "roll_orobas",
        "ElectricShrymp GlassEye PrismaticGem SeaGlass AlchemicalCoffer Driftwood RadiantPearl SandCastle TouchOfOrobas ArchaicTooth",
        "第一组为放电异虾、玻璃眼，再加入一件随机候选：约三分之一为棱彩宝石，否则为海玻璃。第二组从炼金箱、浮木、光辉珍珠、沙堡中抽取。第三组从当时合格的欧洛巴斯之触和远古之牙中抽取；缺少合格候选时不可选。",
    ),
    "DARV": (
        "roll_darv",
        "Astrolabe BlackStar CallingBell EmptyCage PandorasBox RunicPyramid SneckoEye Ectoplasm Sozu PhilosophersStone VelvetChoker DustyTome",
        "可用组各抽1件后洗牌：基础包括星盘、黑星、召唤铃、空鸟笼、符文金字塔、异蛇之眼；潘多拉魔盒需满足可用条件。灵体外质和添水只在第二幕加入，贤者之石和天鹅绒颈圈在第二幕和第三幕均可加入。最后一半概率提供前2件加尘封魔典，另一半概率提供前3件。",
    ),
}


def augment_rules(records: dict[str, dict[str, Any]]) -> None:
    descriptions = Descriptions()

    def names(ids: str) -> str:
        return "、".join(descriptions.name("relics", relic) for relic in ids.split())

    rules = {
        "NONUPEIPE": f"基础9件候选中洗牌取3件；牌组至少有4张未附魔的攻击、技能或能力牌时，加入{names('BeautifulBracelet')}。",
        "TANX": f"基础9件武器中洗牌取3件；牌组至少有3张未附魔的攻击牌时，加入{names('TriBoomerang')}。",
        "VAKUU": f"三组分别洗牌取首件：第一组为{names('BloodSoakedRose WhisperingEarring Fiddle')}；第二组为{names('PreservedFog SereTalon DistinguishedCape')}；第三组为{names('ChoicesParadox MusicBox LordsParasol JeweledMask')}。",
        "TEZCATARA": f"三组各随机提供1件：第一组为{names('VeryHotCocoa YummyCookie')}，有基础打击时追加{names('NutritiousSoup')}；第二组为{names('BiiigHug Storybook ToastyMittens')}；第三组为{names('GoldenCompass PumpkinCandle ToyBox SealOfGold')}。",
        "PAEL": f"第一组从{names('PaelsFlesh PaelsHorn PaelsTears')}中选1件。第二组有{names('PaelsWing')}，至少3张未附魔的牌带有防御标签时加入{names('PaelsClaw')}，至少5张可移除牌时加入{names('PaelsTooth')}；这些候选各出现2份，再加入1份{names('PaelsGrowth')}后随机选1件。第三组从{names('PaelsEye PaelsBlood')}中抽取，没有事件宠物时追加{names('PaelsLegion')}。",
        "OROBAS": f"第一组为{names('ElectricShrymp GlassEye')}，再加入1件随机候选：约三分之一为{names('PrismaticGem')}，否则为{names('SeaGlass')}。第二组从{names('AlchemicalCoffer Driftwood RadiantPearl SandCastle')}中抽取。持有初始稀有度的遗物（含对应升级遗物）时，第三组可出现{names('TouchOfOrobas')}；牌组有{'、'.join(descriptions.name('cards', card) for card in ['Bash', 'Neutralize', 'Unleash', 'FallingStar', 'Dualcast'])}之一时可出现{names('ArchaicTooth')}；两项都不满足时第三组锁定。",
        "DARV": f"可用组各抽1件后洗牌：基础包括{names('Astrolabe BlackStar CallingBell EmptyCage PandorasBox RunicPyramid SneckoEye')}。{names('Ectoplasm Sozu')}只在第二幕加入，{names('PhilosophersStone VelvetChoker')}在第二幕和第三幕均可加入。最后一半概率提供前2件加{names('DustyTome')}，另一半概率提供前3件。",
    }
    assertions = {
        "NONUPEIPE": [
            "cond.swift_eligible_count >= 4",
            "list.push(BeautifulBracelet)",
            "list.into_iter().take(3).collect()",
        ],
        "TANX": [
            "cond.instinct_eligible_count >= 3",
            "list.push(TriBoomerang)",
            "list.into_iter().take(3).collect()",
        ],
        "VAKUU": [
            "rng.shuffle(&mut pool1)",
            "rng.shuffle(&mut pool2)",
            "rng.shuffle(&mut pool3)",
        ],
        "TEZCATARA": [
            "if cond.tezcatara_basic_strike",
            "pool1.push(NutritiousSoup)",
            "next_item(rng, &pool3)",
        ],
        "PAEL": [
            "cond.goopy_eligible_count >= 3",
            "cond.removable_count >= 5",
            "list.extend(doubled)",
            "list.push(PaelsGrowth)",
            "if !cond.has_event_pet",
        ],
        "OROBAS": [
            "ElectricShrymp, GlassEye, item",
            "AlchemicalCoffer, Driftwood, RadiantPearl, SandCastle",
            "if cond.orobas_pool3.is_empty()",
            "if has_starter_relic",
            "if has_transcendence_card",
        ],
        "DARV": [
            "if cond.act_index == 1",
            "if cond.act_index >= 1",
            "sets.push(&[Ectoplasm])",
            "sets.push(&[Sozu])",
            "if rng.next_bool()",
        ],
    }
    for ident, (function, ids, _) in POOLS.items():
        rule = rules[ident]
        conditions = {
            "NONUPEIPE": "第三幕的先古。",
            "TANX": "第三幕的先古。",
            "VAKUU": "第三幕的先古。",
            "TEZCATARA": "第二幕的先古。",
            "PAEL": "第二幕的先古。",
            "OROBAS": "第二幕的先古。",
            "DARV": "第二幕或第三幕的共享先古。",
        }
        choices = []
        for relic in ids.split():
            name = descriptions.name("relics", relic)
            choices.append(
                {
                    "option_id": relic,
                    "label": name,
                    "effect": f"选中后获得{name}。",
                    "anchors": [relic, "self.run_state.relics.push(relic)"],
                }
            )
        records[ident] = {
            "condition": conditions[ident],
            "random_rule": rule,
            "choices": choices,
            "extra_sources": [
                ("boss_ancient_offers.rs", function),
                ("run_manager.rs", "do_boss_relic_pick"),
            ],
            "normal_ancient_pool": True,
            "source_assertions": assertions[ident],
        }
    records["WAR_HISTORIAN_REPY"]["condition"] = (
        "第三幕持有灯火钥匙时，后续未知房变为事件房，并遇到付袭。"
    )
    records["WAR_HISTORIAN_REPY"]["extra_sources"] = [
        ("unknown_room_odds.rs", "lantern_key_redirects_to_war_historian")
    ]
    cards = "Caltrops Clash Distraction DualWield Entrench HelloWorldCard Outmaneuver Rebound RipAndTear Stack"
    records["TRASH_HEAP"]["random_rule"] = (
        f"钻入从{names('DarkstonePeriapt DreamCatcher HandDrill MawBank TheBoot')}中随机获得1件遗物；抓取从{'、'.join(descriptions.name('cards', card) for card in cards.split())}这10张牌中随机添加1张。"
    )
    records["TRASH_HEAP"]["source_assertions"] = cards.split()
    records["ENDLESS_CONVEYOR"]["source_assertions"] = [
        "Self::Caviar | Self::ClamRoll => 6.0",
        "Self::GoldenFysh => 1.0",
        "Self::SpicySnappy | Self::JellyLiver | Self::FriedEel | Self::SuspiciousCondiment => { 3.0 }",
    ]
    records["JUNGLE_MAZE_ADVENTURE"]["source_assertions"] = [
        "rng.next_float_range(-15.0, 15.0) as f32",
        "fn csharp_decimal_from_f32",
    ]
