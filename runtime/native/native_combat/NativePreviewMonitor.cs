using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using HarmonyLib;
using MegaCrit.Sts2.Core.Combat.History;
using MegaCrit.Sts2.Core.Combat.History.Entries;
using MegaCrit.Sts2.Core.Random;

namespace Sts2Headless;

// 副本探针只记录“是否已经消费游戏随机性”，不读取随机数、种子或游标。
public static class NativePreviewMonitor
{
    static bool _installed;
    static readonly Queue<int> KnownDraw = new();
    public static bool Enabled;
    public static bool RandomUsed;
    public static bool UnknownDraw;
    public static bool CosmeticRandomUsed;

    static void Next(Rng __instance)
    {
        if (!Enabled) return;
        if (ReferenceEquals(__instance, Rng.Chaotic)) CosmeticRandomUsed = true;
        else RandomUsed = true;
    }

    public static object Begin(int[] knownTop)
    {
        if (!_installed)
        {
            var harmony = new Harmony("native-runtime.native-preview-random.v1");
            foreach (var method in typeof(Rng).GetMethods(BindingFlags.Public | BindingFlags.Instance).Where(method => method.Name.StartsWith("Next") && !method.IsGenericMethodDefinition))
                harmony.Patch(method, prefix: new HarmonyMethod(typeof(NativePreviewMonitor), nameof(Next)));
            _installed = true;
        }
        KnownDraw.Clear();
        foreach (int reference in knownTop) KnownDraw.Enqueue(reference);
        RandomUsed = UnknownDraw = CosmeticRandomUsed = false;
        Enabled = true;
        return new { enabled = true, monitor_accepted = false };
    }

    public static void Observe(Dictionary<string, object?> row, CombatHistoryEntry entry)
    {
        if (!Enabled) return;
        if (entry is CardDrawnEntry drawn)
        {
            int reference = NativePublicBindings.Reference(drawn.Card);
            if (KnownDraw.Count > 0 && KnownDraw.Peek() == reference) KnownDraw.Dequeue();
            else { KnownDraw.Clear(); UnknownDraw = true; }
        }
        // Chaotic通常供表现使用，但没有逐项证据时也不能据此公布抽样值。
        row["preview_random_before"] = RandomUsed || UnknownDraw || CosmeticRandomUsed;
        row["preview_cosmetic_random_before"] = CosmeticRandomUsed;
    }

    public static object End()
    {
        Enabled = false;
        return new { random_used = RandomUsed, unknown_draw = UnknownDraw, cosmetic_random_used = CosmeticRandomUsed, monitor_accepted = false };
    }
}
