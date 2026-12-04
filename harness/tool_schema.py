"""六工具声明；与战斗执行模块共用，不导入游戏引擎。"""

from typing import Any

def tool_def(name: str, description: str, properties: dict[str, Any], *required: str) -> dict[str, Any]:
    return {'type': 'function', 'function': {'name': name, 'description': description, 'parameters': {'type': 'object', **({'properties': properties} if properties else {}), **({'required': list(required)} if required else {})}}}

TARGET = {'type': ['integer', 'string']}

NUMBER = {'type': 'integer'}

TOOLS = [tool_def('出牌', '按序打出手牌。', {'序列': {'type': 'array', 'description': '填牌号或[牌号,目标号]。', 'items': {'anyOf': [NUMBER, {'type': 'array', 'items': TARGET, 'minItems': 2, 'maxItems': 2}]}}, '结束回合': {'type': 'boolean', 'default': False, 'description': '全部打完且未提前停下时结束回合。'}}, '序列'), tool_def('药水', '使用或丢弃一瓶药水。', {'药水': {**NUMBER, 'description': '当前药水行的栏位号。'}, '动作': {'enum': ['使用', '丢弃'], 'default': '使用'}, '目标': {**TARGET, 'description': '使用时的单体目标号。'}}, '药水'), tool_def('选择', '提交当前选择的编号。', {'选项': {'type': 'array', 'items': NUMBER}}, '选项'), tool_def('结束回合', '结算当前回合。', {}), tool_def('查看', '查看指定牌堆。', {'对象': {'enum': ['抽牌堆', '弃牌堆', '消耗堆']}}, '对象'), tool_def('百科', '按名称或关键词查询游戏规则。', {'关键词': {'type': 'string'}}, '关键词')]
