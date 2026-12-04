"""源教师决策概率与工具界面候选评分分开保存；自动领取不补虚假的网络概率。"""
from release_config import path as release_path

def source_probabilities(tag, compiled):
    values = tag.get('probabilities', [])
    if tag.get('reward_relabelled'):
        prefix = tag.get('matched_source_prefix')
        if prefix is None and tag.get('full_state_equal') and (tag.get('reward_boundary') == 'whole_screen'):
            prefix = len(values)
        values = values[:prefix] if isinstance(prefix, int) else []
        scope = '源奖励推演中实际执行前缀的网络决策'
    elif (tag.get('label') or {}).get('name') == '前往':
        values = [item for item in values if item.get('decision') == 'MAP']
        scope = '源整幕路线推演的MAP网络决策'
    else:
        values = values[:len(compiled)]
        scope = '对应已执行工具前缀的源网络决策'
    return ([item['probability'] for item in values if not item.get('automatic', False)], scope)

def apply(doc, tag):
    compiled = tag.get('compiled_probabilities', [])
    selected, scope = source_probabilities(tag, compiled)
    doc['meta'].update(probability_source=scope, confidence_revision=2)
    for room in doc['rooms']:
        for turn in room['turns']:
            if turn['role'] == 'assistant':
                turn.update(selected_probabilities=selected, compiled_probabilities=[p['probability'] for p in compiled])
