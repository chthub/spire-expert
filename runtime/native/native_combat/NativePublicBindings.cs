using System.Runtime.CompilerServices;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;

namespace Sts2Headless;

// 仅开发侧寻址。引用编号与候选原编号不进入Page可见快照；不按抽牌堆顺序分配公开编号。
public static class NativePublicBindings
{
    sealed class Identity(int number) { public int Number = number; }
    static int _next;
    static readonly ConditionalWeakTable<object, Identity> Ids = new();
    public static int Reference(object value) => Ids.GetValue(value, _ => new Identity(++_next)).Number;
    static int Index<T>(IEnumerable<T> values, object? wanted) where T : class => values.Select((value, index) => (value, index)).Where(pair => ReferenceEquals(pair.value, wanted)).Select(pair => pair.index).DefaultIfEmpty(-1).Single();

    public static object Build(Player player, Decision? decision, RunSession? run)
    {
        var combat = player.PlayerCombatState;
        var hand = combat?.Hand.Cards.ToArray() ?? [];
        var pileRefs = new Dictionary<string, int[]>();
        if (combat != null) {
            pileRefs["hand"] = combat.Hand.Cards.Select(Reference).ToArray();
            pileRefs["draw_pile"] = combat.DrawPile.Cards.Select(Reference).ToArray();
            pileRefs["discard_pile"] = combat.DiscardPile.Cards.Select(Reference).ToArray();
            pileRefs["exhaust_pile"] = combat.ExhaustPile.Cards.Select(Reference).ToArray();
            pileRefs["play_pile"] = combat.PlayPile.Cards.Select(Reference).ToArray();
        }
        var enemies = player.Creature.CombatState?.Enemies.Where(enemy => enemy != null && enemy.IsAlive).ToArray() ?? [];
        var deadEnemies = player.Creature.CombatState?.Enemies.Where(enemy => enemy != null && !enemy.IsAlive).ToArray() ?? [];
        var potions = player.Potions.ToArray();
        var choiceCards = run?.Selecting?.Options.ToArray() ?? [];
        var actions = (decision?.Choices ?? []).Select((choice, index) => {
            string targetKind = "none";
            int? targetIndex = null;
            if (choice.B is Creature target) {
                int enemy = Index(enemies, target);
                if (enemy >= 0) { targetKind = "enemy"; targetIndex = enemy; }
                else if (ReferenceEquals(target, player.Creature)) targetKind = "player";
                else if (ReferenceEquals(target, player.Osty)) { targetKind = "ally"; targetIndex = 0; }
                else targetKind = "unmapped";
            }
            return new {
                candidate = index, kind = choice.Kind.ToString(),
                card_index = choice.Kind == ActionKind.PlayCard ? (int?)Index(hand, choice.A) : null,
                potion_slot = choice.Kind is ActionKind.UsePotion or ActionKind.DiscardPotion ? (int?)Index(potions, choice.A) : null,
                choice_index = choice.Kind == ActionKind.SelectCard ? (int?)Index(choiceCards, choice.A) : null,
                target_kind = targetKind, target_index = targetIndex,
            };
        }).ToArray();
        return new { hand_refs = hand.Select(card => Reference(card)).ToArray(), enemy_refs = enemies.Select(enemy => Reference(enemy)).ToArray(), dead_enemy_refs = deadEnemies.Select(enemy => Reference(enemy)).ToArray(), pile_refs = pileRefs, actions };
    }
}
