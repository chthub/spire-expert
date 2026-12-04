"""未映射/执行失败只隔离当前房间，随后回放原生前缀恢复下一房间。"""


def failed_room(recorder, host, records, index, error, total):
    state=host.json('state')
    run=state.get('run')
    if run is None:
        row=next(row for row in reversed(records) if row['step']<=index)
        run=row['state']['run']
    identity=(run['act'],run['floor'],run.get('coord'))
    end=next((row['step'] for row in records if row['step']>index and (row['state']['run']['act'],row['state']['run']['floor'],row['state']['run'].get('coord'))!=identity),total)
    category='未映射界面' if type(error).__name__=='NativePageError' else '工具编译或执行失败'
    reason=f'{type(error).__name__}: {error}'
    key=(run['act'],tuple(run['coord']) if run.get('coord') is not None else None)
    matches=[room for room in recorder.rooms if room['_key']==key] if recorder else []
    if recorder and not matches:
        kind={'RestSite':'火','Merchant':'店','Monster':'战','Elite':'精','Boss':'首领','Event':'事','Treasure':'宝'}.get(run['room'],'?')
        coord=run.get('coord')
        location=f'{kind}({coord[1]},{coord[0]})' if coord is not None else kind
        room={'_key':key,'room':location,'room_type':kind,'floor':run['floor']-1,'act':run['act']+1,'turns':[],'validation':[]}
        recorder.rooms.append(room)
        matches=[room]
    for room in matches:
        room['validation'].append({'type':'ROOM_FAILURE','status':'error','start':index,'end':end,'reason':reason,'reason_category':category})
        room['failure_category']=category
        room['failure_reason']=reason
    if recorder:
        recorder.current=None
    return end,{'type':'ROOM_FAILURE','status':'error','start':index,'end':end,'reason':reason,'reason_category':category}
