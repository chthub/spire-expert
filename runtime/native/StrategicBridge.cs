// 仅导出当前局外界面的公开属性，不推进对局、不读随机数或未来房间。
using System.Collections;
using System.Reflection;
using System.Text.Json;
using MegaCrit.Sts2.Core.Models;

namespace Sts2Headless;

public static class StrategicBridge
{
    public static bool ToolsEnabled;
    static MegaCrit.Sts2.Core.Entities.Creatures.Creature? tracked;
    static readonly List<object> hpEvents = new();
    static readonly FieldInfo ActiveId = typeof(CombatBridge).GetField("activeId", BindingFlags.Static | BindingFlags.NonPublic)!;
    static void Track(MegaCrit.Sts2.Core.Entities.Creatures.Creature creature)
    {
        if (ReferenceEquals(creature, tracked)) return;
        tracked = creature;
        hpEvents.Clear();
        creature.CurrentHpChanged += (before, after) =>
        {
            if (!ReferenceEquals(creature, tracked) || !MegaCrit.Sts2.Core.Combat.CombatManager.Instance.IsInProgress) return;
            hpEvents.Add(new { entry = (int)ActiveId.GetValue(null)!, hp_before = before, hp_after = after });
        };
    }
    static object? Get(object? obj, string name)
    {
        if (obj == null) return null;
        try { return obj.GetType().GetProperty(name, BindingFlags.Public | BindingFlags.Instance)?.GetValue(obj); }
        catch { return null; }
    }
    static string? Text(object? value)
    {
        if (value == null) return null;
        if (value is string s) return s;
        try
        {
            var method = value.GetType().GetMethods().FirstOrDefault(m => m.Name == "GetFormattedText" && m.GetParameters().Length == 0);
            if (method != null) return method.Invoke(value, null)?.ToString();
        }
        catch { }
        return null;
    }
    static object? PublicValue(object? value)
    {
        if (Scalar(value) is {} scalar) return scalar;
        if (Model(value) is {} model) return model;
        if (value == null) return null;
        var fields = new Dictionary<string, object?>();
        foreach (var key in new[] { "StringValue", "BaseValue", "PreviewValue", "Card", "Relic", "Potion", "Enchantment", "Model" })
        {
            var v = Get(value, key);
            if (v != null && !ReferenceEquals(v, value))
                if ((Scalar(v) ?? Model(v)) is {} result) fields[key] = result;
        }
        return fields.Count > 0 ? fields : value.ToString();
    }
    static object EventVariables()
    {
        var result = new Dictionary<string, object?>();
        var ev = MegaCrit.Sts2.Core.Runs.RunManager.Instance.EventSynchronizer.GetLocalEvent();
        if (ev != null)
            foreach (var variable in ev.DynamicVars.Values)
                result[variable.Name] = PublicValue(variable);
        return result;
    }
    static object Variables(object? loc)
    {
        var result = new Dictionary<string, object?>();
        if (Get(loc, "Variables") is IEnumerable items)
            foreach (var item in items)
            {
                var key = Get(item, "Key")?.ToString();
                var value = Get(item, "Value");
                if (key != null) result[key] = PublicValue(value);
            }
        return result;
    }
    static object? Scalar(object? obj)
    {
        if (obj == null || obj is string || obj is bool || obj is int || obj is long || obj is float || obj is double || obj is decimal) return obj;
        if (obj is Enum) return obj.ToString();
        return null;
    }
    static object? Model(object? obj)
    {
        if (obj is not AbstractModel model) return null;
        var row = new Dictionary<string, object?> { ["id"] = model.Id.Entry, ["kind"] = model.Id.Category };
        foreach (var name in new[] { "CurrentUpgradeLevel", "BaseReplayCount", "IsRemovable", "Amount", "ShowCounter", "DisplayAmount", "IsWax", "IsMelted", "Type", "Rarity" })
            if (Scalar(Get(obj, name)) is {} val) row[name] = val;
        foreach (var name in new[] { "Title", "Description" })
            if (Text(Get(obj, name)) is {} val) row[name] = val;
        if (model is CardModel card)
        {
            row["cost"] = card.EnergyCost.CostsX ? -1 : card.EnergyCost.GetWithModifiers(MegaCrit.Sts2.Core.Entities.Cards.CostModifiers.Local);
            if (card.Enchantment is {} en) row["enchantment"] = Model(en);
            var variables = new Dictionary<string, object?>();
            if (Get(card, "DynamicVars") is IEnumerable entries)
                foreach (var entry in entries)
                {
                    var key = Get(entry, "Key")?.ToString();
                    var value = Get(entry, "Value");
                    if (key != null) variables[key] = new { base_value = Scalar(Get(value, "BaseValue")), value = Scalar(Get(value, "Value")) };
                }
            row["variables"] = variables;
        }
        return row;
    }
    static object DeckCard(CardModel card)
    {
        var row = (Dictionary<string, object?>)Model(card)!;
        row["IsUpgradable"] = card.IsUpgradable;
        row["upgrade_preview"] = Model(Observation.UpgradedCopy(card));
        return row;
    }
    // 仅开发侧存档；包含随机流，绝不进入公开页面。
    public static byte[] Checkpoint()
    {
        return JsonSerializer.SerializeToUtf8Bytes(
            MegaCrit.Sts2.Core.Runs.RunManager.Instance.ToSave(null),
            MegaCrit.Sts2.Core.Saves.JsonSerializationUtility.Options);
    }
    static MegaCrit.Sts2.Core.Rewards.RewardsSet? CurrentRewards => RewardsFlow.Pending?.Set ?? RewardsFlow.ActiveSet;
    static readonly System.Runtime.CompilerServices.ConditionalWeakTable<MegaCrit.Sts2.Core.Rewards.RewardsSet, Dictionary<MegaCrit.Sts2.Core.Rewards.Reward, int>> RewardSlots = new();
    static IEnumerable<MegaCrit.Sts2.Core.Rewards.Reward> RewardEntries(MegaCrit.Sts2.Core.Rewards.RewardsSet set) => set.Rewards.SelectMany(reward => reward is MegaCrit.Sts2.Core.Rewards.LinkedRewardSet linked ? linked.Rewards : new[] {reward});
    static int StableRewardSlot(MegaCrit.Sts2.Core.Rewards.RewardsSet set, MegaCrit.Sts2.Core.Rewards.Reward reward)
    {
        var slots = RewardSlots.GetOrCreateValue(set);
        foreach (var entry in RewardEntries(set)) if (!slots.ContainsKey(entry)) slots[entry] = slots.Count;
        return slots.TryGetValue(reward, out var slot) ? slot : -1;
    }
    static object RewardItems()
    {
        var set = CurrentRewards;
        if (set == null) return new List<object>();
        var entries = RewardEntries(set).ToList();
        var groups = entries.Select(r => r.ParentRewardSet).Where(r => r != null).Distinct().ToList();
        return entries.Select(reward => new {
            slot = StableRewardSlot(set, reward),
            kind = reward.GetType().Name,
            selected = reward.SuccessfullySelected,
            group = reward.ParentRewardSet == null ? -1 : groups.IndexOf(reward.ParentRewardSet),
            relic = Model(Get(reward, "Relic")), potion = Model(Get(reward, "Potion")),
            cards = reward is MegaCrit.Sts2.Core.Rewards.CardReward cards ? cards.Cards.Select(c => Model(c)).ToList() : null,
            special_card = reward is MegaCrit.Sts2.Core.Rewards.SpecialCardReward ? Model(reward.GetType().GetField("_card", BindingFlags.Instance | BindingFlags.NonPublic)?.GetValue(reward)) : null
        }).ToList();
    }
    static int RewardSlot(object? reward) => reward is MegaCrit.Sts2.Core.Rewards.Reward r && CurrentRewards is {} set ? StableRewardSlot(set, r) : -1;
    static object PendingPotions()
    {
        var set = RewardsFlow.Pending?.Set ?? RewardsFlow.ActiveSet;
        return set == null ? new List<object?>() : RewardEntries(set)
            .OfType<MegaCrit.Sts2.Core.Rewards.PotionReward>()
            .Where(reward => !reward.SuccessfullySelected)
            .Select(reward => Model(reward.Potion)).ToList();
    }
    static object? EventShop(Decision? decision)
    {
        if (decision?.Kind != DecisionKind.Shop || RunSession.State.CurrentRoom is not MegaCrit.Sts2.Core.Rooms.EventRoom { CanonicalEvent: MegaCrit.Sts2.Core.Models.Events.FakeMerchant }) return null;
        var current = MegaCrit.Sts2.Core.Runs.RunManager.Instance.EventSynchronizer.GetLocalEvent();
        if (current is not MegaCrit.Sts2.Core.Models.Events.FakeMerchant merchant || merchant.StartedFight) return null;
        var items = new List<object>();
        foreach (var entry in merchant.Inventory.AllEntries)
        {
            var model = Get(entry, "Model");
            if (model == null) continue;
            items.Add(new { k = "RELIC", id = Scalar(Get(Get(model, "Id"), "Entry")),
                cost = Get(entry, "Cost"), stock = Get(entry, "IsStocked") });
        }
        return new { items };
    }

    public static byte[] Public(RunSession run, Decision? decision)
    {
        var state = RunSession.State;
        var player = state.Players[0];
        Track(player.Creature);
        var o = new Dictionary<string, object?>
        {
            ["decision"] = decision?.Kind.ToString(), ["context"] = decision?.Context,
            ["second_boss"] = state.Map.SecondBossMapPoint == null ? null : state.Act.SecondBossEncounter?.Id.Entry,
            ["select_info"] = run.Selecting is { } pc ? new {
                method = pc.Info?.Method, prompt_key = pc.Info?.PromptKey,
                prompt_table = pc.Info?.PromptTable, source = Model(pc.Info?.Source),
                enchantment = Model(pc.Info?.Enchantment), min = pc.Min, max = pc.Max,
                cancelable = pc.Cancelable
            } : null,
            ["hp_events_since_previous_page"] = hpEvents.ToArray(),
            ["rare_card_offset"] = player.PlayerOdds.CardRarity.CurrentValue,
            ["potion_reward_odds"] = new object[] {
                player.PlayerOdds.PotionReward.CurrentValue,
                MegaCrit.Sts2.Core.Hooks.Hook.ShouldForcePotionReward(state, player, MegaCrit.Sts2.Core.Rooms.RoomType.Monster),
                MegaCrit.Sts2.Core.Hooks.Hook.ShouldForcePotionReward(state, player, MegaCrit.Sts2.Core.Rooms.RoomType.Elite)
            },
            ["event_shop"] = EventShop(decision),
            ["pending_potions"] = PendingPotions(),
            ["reward_items"] = RewardItems(),
            ["reward_active_slot"] = RewardSlot(RewardsFlow.ActiveChoice),
            ["reward_can_leave"] = CurrentRewards == null || !CurrentRewards.DisallowSkipping,
            ["event_vars"] = EventVariables(),
            ["bundles"] = FakeScreens.Bundle?.Bundles.Select(bundle => bundle.Select(card => Model(card)).ToList()).ToList(),
            ["deck"] = player.Deck.Cards.Select(c => DeckCard(c)).ToList(),
            ["relics"] = player.Relics.Select(r => Model(r)).ToList(),
            ["potions"] = player.PotionSlots.Select(p => Model(p)).ToList(),
        };
        if (decision != null)
        {
            o["choices"] = decision.Choices.Select(ch => new Dictionary<string, object?>
            {
                ["kind"] = ch.Kind.ToString(), ["label_key"] = ch.Label,
                ["reward_slot"] = RewardSlot(ch.A),
                ["deck_index"] = player.Deck.Cards.ToList().FindIndex(c => ReferenceEquals(c, ch.A)),
                ["potion_slot"] = player.PotionSlots.ToList().FindIndex(p => ReferenceEquals(p, ch.A)),
                ["description_vars"] = Variables(Get(ch.A, "Description")),
                ["title_vars"] = Variables(Get(ch.A, "Title")),
                ["description_key"] = Scalar(Get(Get(ch.A, "Description"), "LocEntryKey")),
                ["description_table"] = Scalar(Get(Get(ch.A, "Description"), "LocTable")),
                ["title_key"] = Scalar(Get(Get(ch.A, "Title"), "LocEntryKey")),
                ["title_table"] = Scalar(Get(Get(ch.A, "Title"), "LocTable")),

                ["key"] = ch.Key, ["a"] = Model(ch.A), ["b"] = Model(ch.B),
                ["text"] = Text(Get(ch.A, "Title")), ["description"] = Text(Get(ch.A, "Description")),
                ["option_text"] = Text(Get(ch.A, "Text")), ["f0"] = ch.F0, ["f1"] = ch.F1, ["f2"] = ch.F2,
            }).ToList();
        }
        var bytes = JsonSerializer.SerializeToUtf8Bytes(o);
        hpEvents.Clear();
        return bytes;
    }
}
