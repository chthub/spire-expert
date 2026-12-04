using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Combat.History.Entries;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models.Powers;
using MegaCrit.Sts2.Core.Models.Afflictions;
using MegaCrit.Sts2.Core.ValueProps;

namespace Sts2Headless;

// 只读取本体公开图标属性与已经发生的历史，不枚举随机流或未来动作。
public static class NativePublicState
{
    static object[] Powers(Creature creature) => creature.Powers.Select(power => (object)new {
        id = power.Id.Entry, amount = power.Amount, display_amount = power.DisplayAmount,
    }).ToArray();

    public static object Build(Player player)
    {
        var state = player.Creature.CombatState;
        if (state == null) return new { available = false };
        var manager = CombatManager.Instance;
        var history = manager.History;
        var mine = history.Entries.Where(entry => entry.Actor == player.Creature).ToArray();
        var draws = mine.OfType<CardDrawnEntry>().ToArray();
        var exhausts = mine.OfType<CardExhaustedEntry>().ToArray();
        var damage = mine.OfType<DamageReceivedEntry>().ToArray();
        var blocks = mine.OfType<BlockGainedEntry>().ToArray();
        var hits = history.Entries.OfType<DamageReceivedEntry>().Where(entry => entry.Dealer == player.Creature && entry.HappenedThisTurn(state) && entry.Result.Props.IsPoweredAttack()).ToArray();
        var aliveEnemies = state.Enemies.Where(enemy => enemy != null && enemy.IsAlive).ToArray();
        var surrounded = player.Creature.Powers.OfType<SurroundedPower>().FirstOrDefault();
        var osty = player.Osty;
        object? companion = osty == null ? null : new {
            hp = osty.CurrentHp, max_hp = osty.MaxHp, block = osty.Block,
            alive = osty.IsAlive, powers = Powers(osty),
        };
        return new {
            available = true,
            side = state.CurrentSide.ToString(),
            player_actions_disabled = manager.PlayerActionsDisabled,
            taking_extra_turn = manager.PlayersTakingExtraTurn.Contains(player),
            facing = surrounded?.Facing.ToString(),
            counters = new {
                cards_drawn_this_combat = draws.Length,
                card_plays_this_combat = history.CardPlaysStarted.Count(entry => entry.Actor == player.Creature),
                cards_exhausted_this_combat = exhausts.Length,
                cards_exhausted_this_turn = exhausts.Count(entry => entry.HappenedThisTurn(state)),
                card_block_gains_this_turn = blocks.Count(entry => entry.HappenedThisTurn(state) && entry.Amount > 0 && entry.CardPlay != null),
                hp_lost_this_turn = damage.Any(entry => entry.HappenedThisTurn(state) && entry.Result.UnblockedDamage > 0),
                unblocked_hits_this_combat = damage.Count(entry => entry.Result.UnblockedDamage > 0),
                bound_card_played_this_turn = history.CardPlaysStarted.Any(entry => entry.Actor == player.Creature && entry.HappenedThisTurn(state) && !entry.CardPlay.Card.IsDupe && entry.CardPlay.Card.Affliction is Bound),
            },
            powered_hits_this_turn = aliveEnemies.Select((enemy, index) => new { enemy = index, hits = hits.Count(entry => entry.Receiver == enemy) }).Where(row => row.hits > 0).ToArray(),
            osty = companion,
            relic_counters = player.Relics.Select(relic => new {
                id = relic.Id.Entry, show_counter = relic.ShowCounter,
                display_amount = relic.ShowCounter ? (int?)relic.DisplayAmount : null,
            }).ToArray(),
        };
    }
}
