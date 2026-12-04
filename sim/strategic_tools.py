"""局外八工具：共享协议、顺序执行、已提交前缀与停点。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

NUMBER = {"type":"integer","minimum":1}
TARGET = {"type":["integer","string"],"minimum":1}
PAIR = {"type":"array","items":NUMBER,"minItems":2,"maxItems":2}
CARD_PAIR = {"type":"array","prefixItems":[NUMBER,TARGET],"minItems":2,"maxItems":2}


def tool_def(name, description, properties, *required):
    return {"type":"function","function":{"name":name,"description":description,
        "parameters":{"type":"object","properties":properties,"additionalProperties":False,
                      **({"required":list(required)} if required else {})}}}


TOOLS: list[dict[str,Any]] = [
    tool_def("前往","进入路线第一格，其余记为后续计划；可以重新调用改计划。",
             {"路线":{"type":"array","items":{"type":"string"},"minItems":1}},"路线"),
    tool_def("奖励","先弃药，再按序领取；只有显式离开才放弃未领奖品。",
             {"领取":{"type":"array","items":{"anyOf":[NUMBER,PAIR]}},
              "弃药":{"type":"array","items":NUMBER},"离开":{"type":"boolean","default":False}}),
    tool_def("购买","按序购买货架商品；移除用[移除,牌组行中的牌面名]。",
             {"序列":{"type":"array","items":{"anyOf":[NUMBER,{"type":"array","prefixItems":[{"const":"移除"},TARGET],"minItems":2,"maxItems":2}]}},
              "离开":{"type":"boolean","default":False}},"序列"),
    tool_def("篝火","按序执行当前篝火选项；有目标时填[选项号,牌面名,...]，目标资格与数量以选项后的可选牌面为准。",
             {"序列":{"type":"array","items":{"anyOf":[NUMBER,{"type":"array","prefixItems":[NUMBER],"items":TARGET,"minItems":2}]}}},"序列"),
    tool_def("选择","提交当前选项编号；牌组目标填写当前可选牌面名。",
             {"选项":{"type":"array","items":TARGET}},"选项"),
    tool_def("药水","在当前局外界面使用或丢弃一瓶药水。",
             {"药水":NUMBER,"动作":{"enum":["使用","丢弃"],"default":"使用"},"目标":TARGET},"药水"),
    tool_def("查看","查看牌组、遗物、药水或本幕地图等当前公开对象；不推进游戏。",{"对象":{"type":"string"}},"对象"),
    tool_def("百科","按名称或关键词查询游戏规则。",{"关键词":{"type":"string"}},"关键词"),
]
FINISHED, CHOICE, REVEAL, INVALID, ROOM_END = "执行完", "需要选择", "随机结果已揭晓", "下一项不合法", "房间结束"


@dataclass
class StepResult:
    applied: list[dict[str,Any]] = field(default_factory=list)
    reason: str = FINISHED
    result: Any = None
    native_steps: list[int] = field(default_factory=list)


@dataclass
class ToolResult:
    reason: str
    applied: list[dict[str,Any]]
    first_unapplied: int | None
    result: Any
    native_steps: list[int]
    display_changes: Any = None

    def text(self):
        from sim.strategic_presentation import result_line
        if self.reason!='查询':
            return result_line(self.reason,len(self.applied),self.first_unapplied,self.display_changes if self.display_changes is not None else self.result)
        return self._query_text()

    def visible_data(self):
        from sim.strategic_presentation import result_payload
        return result_payload(self.reason,len(self.applied),self.first_unapplied,self.display_changes if self.display_changes is not None else self.result)

    def _query_text(self):
        from sim.render import format_text
        return format_text({"执行结果":{"停点":self.reason,"已执行":self.applied,
                            "下一未执行项":None if self.first_unapplied is None else self.first_unapplied+1,
                            "结果":self.result}})


class StrategicPort(Protocol):
    """后端只读公共视图并通过真实合法动作提交，不向工具暴露环境或随机流。"""
    def bind(self, name: str, args: dict[str,Any]) -> list[tuple[str,Any]]: ...
    def perform(self, name: str, item: Any) -> StepResult: ...
    def inspect(self, obj: str) -> Any: ...
    def encyclopedia(self, keyword: str) -> Any: ...


def conforms(value, spec):
    if "anyOf" in spec:
        return any(conforms(value,branch) for branch in spec["anyOf"])
    if "enum" in spec and value not in spec["enum"] or "const" in spec and value != spec["const"]:
        return False
    types={"integer":int,"string":str,"boolean":bool,"array":list,"object":dict}
    expected=spec.get("type")
    if expected and type(value) not in [types[key] for key in ([expected] if isinstance(expected,str) else expected)]:
        return False
    if type(value) is int and value < spec.get("minimum",value):
        return False
    if isinstance(value,list):
        if not spec.get("minItems",0)<=len(value)<=spec.get("maxItems",len(value)):
            return False
        if "prefixItems" in spec:
            prefix=spec["prefixItems"]
            return all(conforms(item,part) for item,part in zip(value[:len(prefix)],prefix,strict=True)) and all(conforms(item,spec.get('items',{})) for item in value[len(prefix):])
        return all(conforms(item,spec.get("items",{})) for item in value)
    if isinstance(value,dict) and expected=="object":
        props=spec["properties"]
        return set(spec.get("required",()))<=value.keys()<=props.keys() and all(conforms(item,props[key]) for key,item in value.items())
    return True


def bind_items(name: str, args: dict[str,Any]) -> list[tuple[str,Any]]:
    """拆成语义项；编号的实体绑定由执行器按请求快照完成。"""
    if name == "前往":
        return [(name,args["路线"])]
    if name == "奖励":
        return [("药水",{"药水":slot,"动作":"丢弃"}) for slot in args.get("弃药",[])] + [(name,item) for item in args.get("领取",[])] + ([("离开奖励",None)] if args.get("离开",False) else [])
    if name == "购买":
        return [(name,item) for item in args["序列"]] + ([("离开商店",None)] if args.get("离开",False) else [])
    if name == "篝火":
        return [(name,item) for item in args["序列"]]
    if name == "选择":
        return [(name,item) for item in args["选项"]]
    if name == "药水":
        return [(name,args)]
    raise ValueError("当前工具不能提交动作")


def invalid_text(error: ValueError | str) -> str:
    text = str(error)
    if '：先' in text or '；请' in text:
        return text
    return text + '；请按当前页面的可选编号、牌面名和工具参数重新调用。'


def run_sequence(game: StrategicPort, name: str, args: dict[str,Any]) -> ToolResult:
    try:
        items=game.bind(name,args)
    except ValueError as error:
        return ToolResult(INVALID,[],0,invalid_text(error),[])
    applied,steps=[],[]
    result=None
    for index,(verb,item) in enumerate(items):
        try:
            step=game.perform(verb,item)
        except ValueError as error:
            return ToolResult(INVALID,applied,index,invalid_text(error),steps)
        applied.extend(step.applied)
        steps.extend(step.native_steps)
        result=step.result
        if step.reason!=FINISHED:
            next_index = index+1 if step.applied else index
            return ToolResult(step.reason,applied,next_index if next_index < len(items) else None,result,steps)
    return ToolResult(FINISHED,applied,None,result,steps)


def query(game,args):
    return ToolResult("查询",[],None,game.inspect(args["对象"]),[])


def encyclopedia(game,args):
    return ToolResult("查询",[],None,game.encyclopedia(args["关键词"]),[])


REGISTRY: dict[str,dict[str,Any]] = {schema['function']['name']:schema for schema in TOOLS}


def dispatch(game: StrategicPort, name: str, args: dict[str,Any]) -> ToolResult:
    if name not in REGISTRY:
        return ToolResult(INVALID,[],0,"工具名称不符合定义；请使用工具声明中的名称。",[],display_changes={'错误':'工具名称不符合定义；请使用工具声明中的名称。'})
    schema=REGISTRY[name]
    if not conforms(args,schema["function"]["parameters"]):
        return ToolResult(INVALID,[],0,"工具参数不符合定义；请按声明填写必填参数与参数类型。",[],display_changes={'错误':'工具参数不符合定义；请按声明填写必填参数与参数类型。'})
    if name in {'查看','百科'}:
        try:
            return query(game,args) if name=='查看' else encyclopedia(game,args)
        except ValueError as error:
            return ToolResult(INVALID,[],0,invalid_text(error),[])
    surface=getattr(game,'surface',None)
    before=surface().snapshot if surface else None
    response=run_sequence(game,name,args)
    if before is not None and surface is not None:
        from sim.strategic_presentation import changes
        response.display_changes=changes(before,surface().snapshot)
        if response.reason==INVALID:
            response.display_changes={**response.display_changes,'错误':response.result}
    return response
