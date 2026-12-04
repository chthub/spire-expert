"""robust_v1 的手写文字库：system 提示、作答要求、选项排版、干扰信息与常用措辞。

这里的句子全部为本题库新写，构建时会与 merged_v5 训练问答和主题库的 system、指令句、模板骨架、
JSON 键名清单做 n-gram 重合检查（见 ``datagen.knowledge.robust_v1``）。
"""

from __future__ import annotations

# ---------------------------------------------------------------- system 提示（四种，其中 none 不发 system）

SYSTEMS: dict[str, str | None] = {
    "none": None,
    "friend": (
        "你是一位玩了很多年《杀戮尖塔2》的老玩家，朋友来问你游戏里的事。"
        "凭记忆作答，回答方式照问题里交代的来。"
    ),
    "quiz": (
        "下面是一组关于电子游戏《杀戮尖塔2》（0.111.0 版本）的知识小测验，不能翻资料。"
        "每道题末尾写明了回答方式，请照办。"
    ),
    "en": (
        "You are helping with a quiz about the video game Slay the Spire 2 (version 0.111.0). "
        "Answer from memory and follow the answer format that each question asks for."
    ),
}

# ---------------------------------------------------------------- 作答要求（中文）

INSTR_SHORT = (
    "直接说出来就行，一个词或一个名字，别加别的话。",
    "回我一个词就够了，不用展开。",
    "只要那个名字本身，句号都可以省掉。",
)
INSTR_UNIT = (
    "请按“数字＋{unit}”的写法回答，比如“3{unit}”，其他的都别写。",
    "回复只写一个带单位的数，例如“7{unit}”。",
    "用“几{unit}”这种格式答，像“12{unit}”这样，不需要过程。",
)
INSTR_FILL = (
    "只写横线上该填的内容。",
    "把横线处缺的东西写出来，别的不用写。",
)
INSTR_CHOICE = (
    "从上面挑一个，只回复它前面的编号。",
    "只需回复选项编号（{labels}之一）。",
    "请回一个编号，不写选项内容。",
)
INSTR_YES_NO = (
    "请回答“{yes}”或“{no}”。",
    "用“{yes}”或者“{no}”一个词回答。",
    "只回“{yes}”或“{no}”。",
)
INSTR_REASON = (
    "先用一句话讲清依据，然后另起一行，以“结论：”开头写出{what}。",
    "请先写一句理由，再换行写“结论：”加上{what}。",
)
INSTR_BRACKET = (
    "可以简单写写思路，但最后务必把{what}放进【】里，例如【{example}】。",
    "想怎么分析都行，{what}请用【】括起来，像【{example}】这样，全文只出现一对【】。",
)
INSTR_JSON = (
    '用一行 JSON 回复，格式为 {{"{key}": {placeholder}}}，不要加其他字段。',
    '请只回复一个 JSON，形如 {{"{key}": {placeholder}}}。',
)
INSTR_KV = (
    "分行写，每行一个“名称：数值”，名称依次用{names}，不写别的。",
    "每行一项，写成“名称：数值”的样子，名称分别是{names}。",
)
INSTR_LIST = (
    "从小到大写出来，数字之间用空格隔开，不写别的。",
    "把这些数按从小到大排好，用空格分开写成一行即可。",
)

# 英文作答要求（中文提问英文作答、英文提问时用）
INSTR_EN_NAME = (
    "Reply with the English name only.",
    "Just give the English name, nothing else.",
)
INSTR_ZH_NAME_FROM_EN = (
    "Answer in Simplified Chinese with just the name.",
    "Reply with the Chinese name only (简体中文).",
)
INSTR_EN_NUMBER = (
    "Answer with just the number.",
    "Reply with a single number and nothing else.",
)
INSTR_EN_YES_NO = (
    "Answer yes or no.",
    "Reply with just yes or no.",
)
INSTR_ZH_YES_NO_EN = (
    "请用英文 yes 或 no 回答。",
    "回答时只写英文单词 yes 或 no。",
)
INSTR_EN_ZH_YES_NO = (
    "Please answer in Chinese: 是 or 不是.",
    "Reply in Chinese with 是 or 不是 only.",
)

# ---------------------------------------------------------------- 选项排版

LABEL_SETS_5 = ("ABCDE", "甲乙丙丁戊", "①②③④⑤", "abcde")
LABEL_SETS_3 = ("ABC", "甲乙丙", "①②③", "abc")
LAYOUTS = (
    "{label}) {text}",
    "{label}：{text}",
    "（{label}）{text}",
    "{label}. {text}",
    "【{label}】{text}",
)
NONE_OPTION = "以上都不对"

# ---------------------------------------------------------------- 干扰信息（不影响答案）
# 只涉及战斗之外的东西（地图、存档、设置、昨天的对局、金币以外的闲聊），不提遗物、能力、药水效果。

DISTRACTORS = (
    "我现在在第二幕的地图上，前面还有两个问号房和一个篝火，刚刚还在纠结要不要绕路。",
    "顺便说一句，我昨天用静默猎手打到第三幕首领就倒了，今天换了个存档重新开。",
    "我是用手柄玩的，界面开了大字号，偶尔会看错数字，所以想跟你确认一下。",
    "朋友在旁边说这个他记得很清楚，但我们俩意见不一样，打了个赌。",
    "这局我的种子是朋友发来的，开局涅奥给的选项都挺普通。",
    "背景音乐我关掉了，游戏速度调到了最快。",
    "我室友刚泡好一壶茶，他也在看我打这一局。",
    "地图上我已经走过了三个普通敌人房和一个商店。",
)
DISTRACTORS_EN = (
    "I'm on the Act 2 map right now with a campfire coming up, and my friend is watching.",
    "I'm playing with a controller and the game speed set to fast.",
)

# ---------------------------------------------------------------- 常用措辞

CHARACTER_ZH = {
    "ironclad": "铁甲战士",
    "silent": "静默猎手",
    "defect": "故障机器人",
    "regent": "储君",
    "necrobinder": "亡灵契约师",
}
CHARACTER_EN = {
    "ironclad": "the Ironclad",
    "silent": "the Silent",
    "defect": "the Defect",
    "regent": "the Regent",
    "necrobinder": "the Necrobinder",
}
CATEGORY_ZH = {
    "cards": "牌",
    "relics": "遗物",
    "potions": "药水",
    "monsters": "敌人",
    "powers": "状态",
    "events": "事件",
}
CATEGORY_EN = {
    "cards": "card",
    "relics": "relic",
    "potions": "potion",
    "monsters": "enemy",
    "powers": "power",
    "events": "event",
}
PILE_ALIASES = {
    "手牌": ["手牌", "手里", "手中", "留在手里", "留在手牌"],
    "弃牌堆": ["弃牌堆", "弃牌区"],
    "消耗牌堆": ["消耗牌堆", "消耗堆", "消耗区", "被消耗"],
    "抽牌堆": ["抽牌堆"],
}
KEYWORDS = ("消耗", "虚无", "保留", "固有", "不能打出", "奇巧", "重放", "永恒")
