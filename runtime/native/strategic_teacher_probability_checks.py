"""实际工具调用与独立老师重评估记录的一致性检查。"""
import json
import math


def check(turn,example,teacher):
    if example is None:return ['缺少示范记录']
    call=json.loads(turn['text'])
    ids=example['teacher_action_ids']
    if not ids:
        return [] if call['name'] in {'查看','百科'} else ['缺少实际动作概率']
    if any(not isinstance(index,int) or index<0 or index>=len(teacher) for index in ids):return ['实际动作概率引用越界']
    selected=[teacher[index] for index in ids]
    probabilities=[row['probability'] for row in selected]
    values=[row['value'] for row in selected]
    if any(not math.isfinite(value) or not 0<=value<=1 for value in probabilities):return ['实际动作概率数值非法']
    if any(not math.isfinite(value) for value in values):return ['实际动作价值数值非法']
    errors=[]
    if probabilities!=example['selected_probabilities']:errors.append('实际动作概率绑定不一致')
    if values!=example['value_outputs']:errors.append('实际动作价值绑定不一致')
    product=math.prod(probabilities)
    if not math.isclose(product,example['probability_product'],rel_tol=1e-12,abs_tol=1e-300):errors.append('实际动作概率连乘不一致')
    if any(value==0 for value in probabilities):
        if not example['zero_probability'] or example['log_probability'] is not None:errors.append('零概率记录不一致')
    elif not math.isclose(sum(math.log(value) for value in probabilities),example['log_probability'],rel_tol=1e-12,abs_tol=1e-12):errors.append('实际动作对数概率不一致')
    return errors
