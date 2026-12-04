"""房间级检查结果与不可用原因排行；不放宽任何逐条检查。"""
from collections import defaultdict


def category(reason):
    if '选牌屏用途未对应:' in reason:
        return '未映射选牌用途:'+reason.split('选牌屏用途未对应:',1)[1].split(' 选 ',1)[0]
    if 'NativePageError:' in reason:
        return '页面未映射:'+reason.split('NativePageError:',1)[1].split(':',1)[0]
    if '用药前药栏发生变化' in reason:
        return '奖励领取与用药需分段'
    if '待选择缺少原过程' in reason:
        return '奖励续选目标未对应'
    return '工具执行失败:'+reason.split(':',1)[0]


def ranking(viewers):
    result=defaultdict(lambda:{'rooms':0,'games':set(),'example':None})
    total=unusable=0
    for key,viewer in viewers:
        for index,room in enumerate(viewer['rooms']):
            total+=1
            unusable+=not room['training_usable']
            for reason in set(room.get('unusable_reason_categories',[])):
                row=result[reason]
                row['rooms']+=1
                row['games'].add(key)
                if row['example'] is None:row['example']={'key':key,'room_index':index,'room':room['room']}
    rows=[{'category':key,'rooms':value['rooms'],'games':len(value['games']),'example':value['example']} for key,value in result.items()]
    rows.sort(key=lambda row:(-row['games'],-row['rooms'],row['category']))
    return {'rooms':total,'unusable_rooms':unusable,'usable_rooms':total-unusable,'ranking':rows}


def terminal_categories(room,audits=None):
    reasons=[]
    for scene in room.get('validation',[]):
        status=scene.get('status')
        if status=='error':reasons.append(category(scene.get('reason','未知执行错误')))
        elif status=='different':
            full=(audits or {}).get((scene.get('start'),scene.get('end')),scene)
            paths=[item['path'] for item in full.get('differences',[])]
            if paths and all(path=='/win_time' for path in paths):reasons.append('严格终态差异:win_time')
            elif any('potion' in path for path in paths):reasons.append('严格终态差异:药水记录或药栏位置')
            elif scene.get('type')=='MINIGAME':reasons.append('严格终态差异:小游戏选格')
            elif any('/deck/' in path for path in paths):reasons.append('严格终态差异:牌组实例或牌面')
            else:reasons.append('严格终态差异:'+str(scene.get('type','未知界面')))
        elif status!='equal':reasons.append('终态未核验')
    if not room.get('validation'):reasons.append('房间没有核验记录')
    if room.get('failure_reason'):reasons.append(category(room['failure_reason']))
    if not room.get('usable',False) and not reasons:reasons.append('路线或房间未验收')
    return sorted(set(reasons))
