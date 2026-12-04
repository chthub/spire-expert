using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Combat.History;
using MegaCrit.Sts2.Core.Combat.History.Entries;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;

namespace Sts2Headless;

// 订阅本体“事件已发生、AfterX钩子之前”的历史通知；不执行游戏动作，不推断触发来源。
public static class NativeEventRecorder
{
    static CombatHistory? _history;
    static Player? _player;
    static int _offset;
    static MonsterModel? _activeMove;
    static readonly List<Dictionary<string, object?>> Rows = new();
    public static bool Enabled = true;

    static object? Unit(Creature? creature)
    {
        if (creature == null) return null;
        string kind = creature.IsPlayer ? "player" : ReferenceEquals(creature, _player?.Osty) ? "osty" : "monster";
        return new { kind, uid = NativePublicBindings.Reference(creature), id = creature.ModelId.Entry };
    }

    static void Card(Dictionary<string, object?> row, CardModel card)
    {
        row["card"] = card.Id.Entry;
        row["upgraded"] = card.IsUpgraded;
        row["card_ref"] = NativePublicBindings.Reference(card);
    }

    static void Changed()
    {
        if (!Enabled || _history == null) return;
        var entries = _history.Entries.ToArray();
        if (entries.Length < _offset) { Rows.Clear(); _offset = 0; _activeMove = null; }
        for (; _offset < entries.Length; _offset++) {
            var entry = entries[_offset];
            // 本体的MonsterPerformedMove历史在招式末尾追加。用正在实行动作的公开状态在首个效果前标记，保持原工具的行动分段。
            var acting = _player?.Creature.CombatState?.Enemies.Select(enemy => enemy.Monster).FirstOrDefault(monster => monster != null && monster.IsPerformingMove);
            if (entry is not MonsterPerformedMoveEntry && acting != null && !ReferenceEquals(acting, _activeMove)) {
                Rows.Add(new Dictionary<string, object?> { ["sequence"] = _offset, ["kind"] = "monster_move", ["monster"] = Unit(acting.Creature), ["move_id"] = acting.NextMove.Id });
                _activeMove = acting;
            }
            var row = new Dictionary<string, object?> { ["sequence"] = _offset, ["actor"] = Unit(entry.Actor) };
            switch (entry) {
                case DamageReceivedEntry damage:
                    row["kind"] = "damage";
                    row["receiver"] = Unit(damage.Receiver);
                    row["dealer"] = Unit(damage.Dealer);
                    row["blocked"] = damage.Result.BlockedDamage;
                    row["unblocked"] = damage.Result.UnblockedDamage;
                    row["hp_after"] = damage.Receiver.CurrentHp;
                    row["hp_before"] = damage.Receiver.CurrentHp + damage.Result.UnblockedDamage - damage.Result.OverkillDamage;
                    if (damage.CardSource != null) row["source"] = new { kind = "card", id = damage.CardSource.Id.Entry };
                    break;
                case BlockGainedEntry block:
                    row["kind"] = "block"; row["creature"] = Unit(block.Actor); row["amount"] = block.Amount;
                    if (block.CardPlay != null) row["source"] = new { kind = "card", id = block.CardPlay.Card.Id.Entry };
                    break;
                case PowerReceivedEntry power:
                    row["kind"] = "power"; row["creature"] = Unit(power.Actor); row["power"] = power.Power.Id.Entry; row["amount"] = power.Amount;
                    break;
                case CardDrawnEntry drawn:
                    row["kind"] = "card_drawn"; Card(row, drawn.Card); row["from_hand_draw"] = drawn.FromHandDraw;
                    break;
                case CardGeneratedEntry generated:
                    row["kind"] = "card_generated"; Card(row, generated.Card); row["pile"] = generated.Card.Pile?.Type.ToString();
                    break;
                case CardDiscardedEntry discarded:
                    row["kind"] = "card_discarded"; Card(row, discarded.Card);
                    break;
                case CardExhaustedEntry exhausted:
                    row["kind"] = "card_exhausted"; Card(row, exhausted.Card);
                    break;
                case CardPlayStartedEntry started:
                    row["kind"] = "card_play_started"; Card(row, started.CardPlay.Card); row["auto_played"] = started.CardPlay.IsAutoPlay; row["target"] = Unit(started.CardPlay.Target);
                    break;
                case CardPlayFinishedEntry finished:
                    row["kind"] = "card_play_finished"; Card(row, finished.CardPlay.Card); row["target"] = Unit(finished.CardPlay.Target);
                    break;
                case MonsterPerformedMoveEntry move:
                    if (ReferenceEquals(_activeMove, move.Monster)) { _activeMove = null; continue; }
                    row["kind"] = "monster_move"; row["monster"] = Unit(move.Actor); row["move_id"] = move.Move.Id;
                    _activeMove = null;
                    break;
                case PotionUsedEntry potion:
                    row["kind"] = "potion_used"; row["potion"] = potion.Potion.Id.Entry; row["target"] = Unit(potion.Target);
                    break;
                default: continue;
            }
            Rows.Add(row);
        }
    }

    public static object Build(Player player)
    {
        var current = CombatManager.Instance.History;
        if (!ReferenceEquals(_history, current)) {
            if (_history != null) _history.Changed -= Changed;
            _history = current; _player = player; Rows.Clear(); _activeMove = null;
            // 入战前已发生的事件只用历史计数，不倒推其HP中间值；后续逐事件实时记录。
            _offset = current.Entries.Count();
            current.Changed += Changed;
        }
        Changed();
        return new { offset = _offset, events = Rows.ToArray() };
    }
}
