using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Text.Json;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Random;

namespace Sts2Headless;

// 只按已公开卡牌属性排序后洗未知牌；真实抽牌位置和对象引用编号不参与采样。
// 顶底引用仅由主局已公开位置跟踪器传入；尚未验收跟踪器时不得标为honest。
public static class NativeWorldDraw
{
    static readonly string[] PublicCardFields = { "id", "name", "cost", "base_cost", "persistent_cost", "played_cost", "stable_cost", "star_cost", "persistent_star_cost", "has_star_cost_x", "type", "target_type", "upgraded", "upgrade_level", "replay_count", "stats", "description", "keywords", "enchantment", "enchantment_amount", "affliction", "affliction_amount", "will_retain", "sly_this_turn", "tinker_time_rider" };

    static object? Canonical(JsonElement value) => value.ValueKind switch {
        JsonValueKind.Object => value.EnumerateObject().OrderBy(property => property.Name).ToDictionary(property => property.Name, property => Canonical(property.Value)),
        JsonValueKind.Array => value.EnumerateArray().Select(Canonical).ToArray(),
        JsonValueKind.Null => null,
        _ => value.Clone(),
    };

    public static object PerturbUnknownForDiagnostic(int[] top, int[] bottom)
    {
        var draw = RunSession.State.Players[0].PlayerCombatState!.DrawPile;
        var field = typeof(CardPile).GetField("_cards", BindingFlags.Instance | BindingFlags.NonPublic)!;
        var cards = (List<CardModel>)field.GetValue(draw)!;
        var pinned = top.Concat(bottom).ToHashSet();
        var positions = cards.Select((card, index) => (card, index)).Where(row => !pinned.Contains(NativePublicBindings.Reference(row.card))).Select(row => row.index).ToArray();
        var unknown = positions.Select(index => cards[index]).Reverse().ToArray();
        for (int index = 0; index < positions.Length; index++) cards[positions[index]] = unknown[index];
        return new { unknown_cards_permuted = unknown.Length, diagnostic_only = true };
    }

    public static object Resample(RunSession run, Decision? decision, ulong seed, int[] top, int[] bottom)
    {
        var player = RunSession.State.Players[0];
        var pile = player.PlayerCombatState?.DrawPile ?? throw new InvalidOperationException("副本没有战斗抽牌堆");
        var field = typeof(CardPile).GetField("_cards", BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException("缺少抽牌堆列表");
        var cards = (List<CardModel>)field.GetValue(pile)!;
        using var doc = JsonDocument.Parse(CombatBridge.Board(run, decision));
        var metadata = doc.RootElement.GetProperty("draw_pile").EnumerateArray().ToArray();
        if (cards.Count != metadata.Length) throw new InvalidOperationException("抽牌公开清单数量不同");
        var lookup = cards.ToDictionary(card => NativePublicBindings.Reference(card));
        if (top.Concat(bottom).Distinct().Count() != top.Length + bottom.Length || top.Concat(bottom).Any(reference => !lookup.ContainsKey(reference)))
            throw new InvalidOperationException("公开顶底引用重复或不在抽牌堆");
        var pinned = top.Concat(bottom).ToHashSet();
        var unknown = cards.Select((card, index) => new {
            card,
            key = JsonSerializer.Serialize(PublicCardFields.Where(name => metadata[index].TryGetProperty(name, out _)).ToDictionary(name => name, name => Canonical(metadata[index].GetProperty(name))))
        }).Where(row => !pinned.Contains(NativePublicBindings.Reference(row.card))).OrderBy(row => row.key, StringComparer.Ordinal).Select(row => row.card).ToList();
        var rng = new Rng(seed, "native_world_unknown_draw");
        for (int index = unknown.Count - 1; index > 0; index--)
        {
            int other = rng.NextInt(index + 1);
            (unknown[index], unknown[other]) = (unknown[other], unknown[index]);
        }
        // CardPile.MoveToTopInternal插入0、MoveToBottomInternal追加末尾；两个输入均按物理顶→底顺序。
        cards.Clear();
        cards.AddRange(top.Select(reference => lookup[reference]));
        cards.AddRange(unknown);
        cards.AddRange(bottom.Select(reference => lookup[reference]));
        return new { draw_resampled = true, unknown_cards = unknown.Count, pinned_top = top.Length, pinned_bottom = bottom.Length, pins_tracker_accepted = false, honest_world_acceptance = false };
    }
}
