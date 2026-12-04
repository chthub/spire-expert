using System.Reflection;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;

namespace Sts2Headless;

// 独立诊断宿主的牌面预览扩展。复用本体显示API与既有AlphaDefect预览，禁止出牌或抽随机数。
public static class NativePublicBoard
{
    static readonly MethodInfo PreviewMethod = typeof(Observation).GetMethod(
        "Preview", BindingFlags.NonPublic | BindingFlags.Static)
        ?? throw new InvalidOperationException("缺少本体牌面预览接口");
    static readonly MethodInfo XHitsMethod = typeof(Observation).GetMethod(
        "XHits", BindingFlags.NonPublic | BindingFlags.Static)
        ?? throw new InvalidOperationException("缺少本体X费段数预览接口");

    static object Preview(CardModel card, Creature? target)
    {
        var values = ((float damage, float block, float hits))PreviewMethod.Invoke(null, new object?[] { card, target })!;
        // 不受旧网络格式19的展示开关影响；仍调用原生钩子与既有预览取法。
        if (values.damage >= 0)
            values.hits = (float)XHitsMethod.Invoke(null, new object[] { card, values.hits })!;
        // 和游戏卡面一样，将最终显示的伤害、格挡取整；不套用额外战斗公式。
        return new {
            damage = values.damage < 0 ? (int?)null : (int)MathF.Floor(values.damage),
            block = values.block < 0 ? (int?)null : (int)MathF.Floor(values.block),
            hits = Math.Max(0, (int)values.hits),
            // 原始预览变量留在诊断数据；公开文本层仅取本卡模板引用的变量。
            variables = card.DynamicVars.ToDictionary(pair => pair.Key, pair => pair.Value.PreviewValue),
        };
    }

    public static object Build(Player player, RunSession? run = null, Decision? decision = null)
    {
        var combat = player.PlayerCombatState;
        var state = player.Creature.CombatState;
        if (combat == null || state == null)
            return new { schema = "native-public-v7", hand = Array.Empty<object>(), choice_cards = Array.Empty<object>(), visible = NativePublicState.Build(player), binding = NativePublicBindings.Build(player, decision, run), history = NativeEventRecorder.Build(player) };
        // 与只读exporter CombatPlayState完全一致：本体列表含死亡敌人，公开列表只编号存活者。
        var enemies = state.Enemies.Where(enemy => enemy != null && enemy.IsAlive).ToArray();
        object Row(CardModel card, int index)
        {
            // 非手牌可能保留先前的显示缓存。恢复原值而非重新算无目标值，保证只读查询。
            var saved = card.DynamicVars.Values.Select(variable => (
                Variable: variable, Base: variable.BaseValue,
                Enchanted: variable.EnchantedValue, Preview: variable.PreviewValue)).ToArray();
            try
            {
                var normal = Preview(card, null);
                var targets = enemies.Select((enemy, target) => new { target, preview = Preview(card, enemy) }).ToArray();
                return new { index, id = card.Id.ToString(), untargeted = normal, per_target = targets };
            }
            finally
            {
                foreach (var old in saved)
                {
                    if (old.Variable.BaseValue != old.Base) old.Variable.BaseValue = old.Base;
                    old.Variable.EnchantedValue = old.Enchanted;
                    old.Variable.PreviewValue = old.Preview;
                }
            }
        }
        var rows = combat.Hand.Cards.Select(Row).ToArray();
        var choices = run?.Selecting is {} choice ? choice.Options.Select(Row).ToArray() : Array.Empty<object>();
        return new { schema = "native-public-v7", hand = rows, choice_cards = choices, visible = NativePublicState.Build(player), binding = NativePublicBindings.Build(player, decision, run), history = NativeEventRecorder.Build(player) };
    }
}
