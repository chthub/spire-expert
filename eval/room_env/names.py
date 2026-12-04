"""协议工具名用ASCII，页面与参数保留中文。"""
NAMES = dict(zip(['前往','奖励','购买','篝火','选择','药水','查看','百科','出牌','结束回合'], ['travel','reward','buy','rest','choose','potion','inspect','encyclopedia','play','end_turn']))
REVERSE = {v:k for k,v in NAMES.items()}
