"""恢复失败时按原生已发生房间补不可用记录，不能把后续房间丢出分母。"""


def mark_tail(recorder,records,index,error,battles=()):
    seen=set()
    for row in records:
        if row['step']<index:continue
        run=row['state']['run']
        key=(run['act'],tuple(run['coord']) if run.get('coord') is not None else None)
        if key in seen:continue
        seen.add(key)
        matches=[room for room in recorder.rooms if room['_key']==key]
        if not matches:
            kind={'RestSite':'火','Merchant':'店','Monster':'战','Elite':'精','Boss':'首领','Event':'事','Treasure':'宝'}.get(run['room'],'?')
            coord=run.get('coord')
            room={'_key':key,'room':f'{kind}({coord[1]},{coord[0]})' if coord is not None else kind,'room_type':kind,'floor':run['floor']-1,'act':run['act']+1,'turns':[],'validation':[]}
            recorder.rooms.append(room)
            matches=[room]
        for room in matches:
            reason=f'后续状态无法衔接:{type(error).__name__}: {error}'
            room['failure_reason']=reason
            room['failure_category']='后续状态无法衔接'
            room['validation'].append({'type':'TAIL_FAILURE','status':'error','start':index,'end':records[-1]['step']+1,'reason':reason})
    first=next((row['state']['run'] for row in records if row['step']>=index),None)
    for battle in battles:
        if battle.get('kind')!='entry' or first is None or (battle['act'],battle['floor'])<(first['act'],first['floor']):continue
        if any(room['act']==battle['act']+1 and room['floor']==battle['floor']-1 for room in recorder.rooms):continue
        # 阵亡末战可能没有战后战略页，仍按原生战斗入场计入房间分母。
        kind={'Monster':'战','Elite':'精','Boss':'首领'}.get(battle['room'],'战')
        recorder.rooms.append({'_key':(battle['act'],('battle',battle['floor'])),'room':f"{kind}(层{battle['floor']})",'room_type':kind,'floor':battle['floor']-1,'act':battle['act']+1,'turns':[],'failure_category':'后续状态无法衔接','failure_reason':str(error),'validation':[{'type':'TAIL_FAILURE','status':'error','start':index,'end':records[-1]['step']+1,'reason':f'后续状态无法衔接:{error}'}]})
