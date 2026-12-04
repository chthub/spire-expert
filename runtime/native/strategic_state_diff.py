"""诊断侧逐字段比较，不用于模型输入。"""


def field_differences(expected,actual,path=''):
    if type(expected) is not type(actual):
        return [{'path':path,'expected':expected,'actual':actual}]
    if isinstance(expected,dict):
        result=[]
        for key in sorted(expected.keys()|actual.keys()):
            child=f'{path}/{key}'
            if key not in expected or key not in actual:
                result.append({'path':child,'expected':expected.get(key),'actual':actual.get(key),'missing':'expected' if key not in expected else 'actual'})
            else:
                result.extend(field_differences(expected[key],actual[key],child))
        return result
    if isinstance(expected,list):
        result=[]
        if len(expected)!=len(actual):
            result.append({'path':path+'/length','expected':len(expected),'actual':len(actual)})
        for index,(left,right) in enumerate(zip(expected,actual)):
            result.extend(field_differences(left,right,f'{path}/{index}'))
        return result
    return [] if expected==actual else [{'path':path,'expected':expected,'actual':actual}]
