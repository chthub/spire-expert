using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Threading;
using HarmonyLib;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Models;

namespace Sts2Headless;

// 从实际牌堆命令跟踪确定的顶底位置，不读取未知牌序来推断已知位置。
// 未覆盖路径一律忘记位置；通过真实回放和命令级测试前不用于正式honest标记。
public static class NativeKnownPositions
{
    sealed class Pins { public readonly List<CardModel> Top = new(); public readonly List<CardModel> Bottom = new(); }
    static readonly ConditionalWeakTable<CardPile, Pins> States = new();
    static readonly AsyncLocal<CardPilePosition?> Position = new();
    static readonly AsyncLocal<bool> Shuffling = new();
    static bool _installed;
    public static bool Enabled = true;

    public static void Install()
    {
        if (_installed) return;
        var harmony = new Harmony("native-runtime.native-known-positions.v1");
        void Patch(MethodBase method, string? prefix = null, string? postfix = null) => harmony.Patch(method,
            prefix: prefix == null ? null : new HarmonyMethod(typeof(NativeKnownPositions), prefix),
            postfix: postfix == null ? null : new HarmonyMethod(typeof(NativeKnownPositions), postfix));
        var add = typeof(CardPileCmd).GetMethods().Single(method => method.Name == "Add" && method.GetParameters().Length == 6 && method.GetParameters()[0].ParameterType == typeof(IEnumerable<CardModel>) && method.GetParameters()[1].ParameterType == typeof(CardPile));
        Patch(add, nameof(BeginAdd), nameof(EndAdd));
        Patch(AccessTools.Method(typeof(CardPile), "AddInternal"), postfix: nameof(Added));
        Patch(AccessTools.Method(typeof(CardPile), "RemoveInternal"), postfix: nameof(Removed));
        Patch(AccessTools.Method(typeof(CardPile), "MoveToTopInternal"), postfix: nameof(ToTop));
        Patch(AccessTools.Method(typeof(CardPile), "MoveToBottomInternal"), postfix: nameof(ToBottom));
        Patch(AccessTools.Method(typeof(CardPile), "RandomizeOrderInternal"), prefix: nameof(Forget));
        Patch(AccessTools.Method(typeof(CardPileCmd), "Shuffle"), nameof(BeginShuffle), nameof(EndShuffle));
        Patch(AccessTools.Method(typeof(CardPile), "Clear"), prefix: nameof(Forget));
        _installed = true;
    }

    static void BeginAdd(CardPilePosition position, out CardPilePosition? __state)
    {
        __state = Position.Value;
        Position.Value = position;
    }
    static void EndAdd(CardPilePosition? __state) => Position.Value = __state;
    static void BeginShuffle(MegaCrit.Sts2.Core.Entities.Players.Player player, out bool __state)
    {
        __state = Shuffling.Value;
        Shuffling.Value = true;
        if (player.PlayerCombatState != null) Forget(player.PlayerCombatState.DrawPile);
    }
    static void EndShuffle(bool __state) => Shuffling.Value = __state;
    static bool IsDraw(CardPile pile) => Enabled && pile.Type == PileType.Draw;
    static void Forget(CardPile __instance)
    {
        if (!IsDraw(__instance)) return;
        var pins = States.GetOrCreateValue(__instance);
        pins.Top.Clear(); pins.Bottom.Clear();
    }
    static void Removed(CardPile __instance, CardModel card)
    {
        if (!IsDraw(__instance)) return;
        var pins = States.GetOrCreateValue(__instance);
        pins.Top.Remove(card); pins.Bottom.Remove(card);
    }
    static void Added(CardPile __instance, CardModel card)
    {
        if (!IsDraw(__instance)) return;
        if (Shuffling.Value) { Forget(__instance); return; }
        if (Position.Value == CardPilePosition.Top) ToTop(__instance, card);
        else if (Position.Value == CardPilePosition.Bottom) ToBottom(__instance, card);
        else Forget(__instance);
    }
    static void ToTop(CardPile __instance, CardModel card)
    {
        if (!IsDraw(__instance)) return;
        var pins = States.GetOrCreateValue(__instance);
        pins.Top.Remove(card); pins.Bottom.Remove(card);
        pins.Top.Insert(0, card);
    }
    static void ToBottom(CardPile __instance, CardModel card)
    {
        if (!IsDraw(__instance)) return;
        var pins = States.GetOrCreateValue(__instance);
        pins.Top.Remove(card); pins.Bottom.Remove(card);
        pins.Bottom.Add(card);
    }

    public static object Bench()
    {
        Install();
        var player = RunSession.State.Players[0];
        var combat = player.PlayerCombatState ?? throw new InvalidOperationException("夹具不在战斗中");
        var card = combat.Hand.Cards.FirstOrDefault() ?? combat.DiscardPile.Cards.FirstOrDefault()
            ?? throw new InvalidOperationException("夹具没有公开可移动牌");
        var draw = combat.DrawPile;
        var checks = new List<object>();
        foreach (var position in new[] { CardPilePosition.Top, CardPilePosition.Bottom, CardPilePosition.Random })
        {
            var task = Pump.Instance.Start(async () => { await CardPileCmd.Add(card, draw, position, skipVisuals: true); });
            Pump.Instance.RunUntilIdle();
            if (!task.IsCompleted) throw new InvalidOperationException("顶底命令夹具尚未结算");
            task.GetAwaiter().GetResult();
            var pins = States.GetOrCreateValue(draw);
            bool passed = position == CardPilePosition.Top ? pins.Top.FirstOrDefault() == card && draw.Cards.First() == card
                : position == CardPilePosition.Bottom ? pins.Bottom.LastOrDefault() == card && draw.Cards.Last() == card
                : pins.Top.Count == 0 && pins.Bottom.Count == 0;
            checks.Add(new { position = position.ToString(), passed, top = pins.Top.Count, bottom = pins.Bottom.Count });
            if (!passed) throw new InvalidOperationException("顶底命令跟踪夹具失败：" + position);
        }
        return new { checks, tracker_accepted = false, diagnostic_only = true };
    }

    public static object Build(CardPile pile)
    {
        var pins = States.GetOrCreateValue(pile);
        // 既有观测器从建局起跟踪顶部；只读取其已经证明公开的前缀长度。
        int nativeKnown = Observation.DrawTop.Known(pile);
        var top = nativeKnown > pins.Top.Count ? pile.Cards.Take(nativeKnown).ToArray() : pins.Top.ToArray();
        var bottom = pins.Bottom.ToArray();
        bool matches = top.Length + bottom.Length <= pile.Cards.Count
            && top.Select((card, index) => ReferenceEquals(card, pile.Cards[index])).All(value => value)
            && bottom.Select((card, index) => ReferenceEquals(card, pile.Cards[pile.Cards.Count - bottom.Length + index])).All(value => value);
        if (!matches) throw new InvalidOperationException("公开顶底记录与当前牌堆不一致");
        return new { pinned_top_refs = top.Select(NativePublicBindings.Reference).ToArray(), pinned_bottom_refs = bottom.Select(NativePublicBindings.Reference).ToArray(), tracker_accepted = false };
    }
}
