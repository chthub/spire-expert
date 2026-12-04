using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Text;
using MegaCrit.Sts2.Core.Random;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Entities.Rngs;

namespace Sts2Headless;

// 只由调用方独立world seed生成随机状态，不从真局种子、游标或随机数派生。
// 抽牌未知顺序尚未重采样，因此本RPC不能单独标为honest。
public static class NativeWorldRandom
{
    const BindingFlags Fields = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;

    static ulong Mix(ulong seed, string name)
    {
        ulong hash = 14695981039346656037UL ^ seed;
        foreach (byte value in Encoding.UTF8.GetBytes(name)) hash = unchecked((hash ^ value) * 1099511628211UL);
        return hash;
    }

    static void SetBacking(object target, string name, object value)
    {
        var field = target.GetType().GetField("<" + name + ">k__BackingField", Fields)
            ?? throw new InvalidOperationException("随机集合缺少可重置字段：" + name);
        field.SetValue(target, value);
    }

    public static object Resample(HeapSnapshot snapshot, ulong seed)
    {
        var names = new Dictionary<Rng, string>(ReferenceEqualityComparer.Instance);
        int runIndex = 0, playerIndex = 0;
        foreach (var set in snapshot.LiveObjects.OfType<RunRngSet>())
        {
            foreach (var type in Enum.GetValues<RunRngType>()) names.TryAdd(set.GetRng(type), "run/" + runIndex + "/" + type);
            var fresh = new RunRngSet("NATIVEWORLD" + Mix(seed, "run/" + runIndex).ToString("X16"));
            SetBacking(set, "Seed", fresh.Seed);
            SetBacking(set, "StringSeed", fresh.StringSeed);
            runIndex++;
        }
        foreach (var set in snapshot.LiveObjects.OfType<PlayerRngSet>())
        {
            foreach (var type in Enum.GetValues<PlayerRngType>()) names.TryAdd(set.GetRng(type), "player/" + playerIndex + "/" + type);
            SetBacking(set, "Seed", Mix(seed, "player/" + playerIndex));
            playerIndex++;
        }
        names.TryAdd(Rng.Chaotic, "global/Chaotic");
        var enemies = RunSession.State.Players[0].Creature.CombatState?.Enemies.ToArray() ?? [];
        foreach (var owner in snapshot.LiveObjects)
            for (var type = owner.GetType(); type != null; type = type.BaseType)
                foreach (var field in type.GetFields(Fields).OrderBy(field => field.Name))
                    if (field.FieldType == typeof(Rng) && field.GetValue(owner) is Rng rng && !names.ContainsKey(rng))
                    {
                        string key = type.FullName + "/" + field.Name;
                        if (owner is MonsterModel monster)
                            key += "/" + monster.Id.Entry + "/" + Array.FindIndex(enemies, enemy => ReferenceEquals(enemy, monster.Creature));
                        else if (owner is AbstractModel model) key += "/" + model.Id.Entry;
                        names.Add(rng, key);
                    }
        int unknown = snapshot.LiveObjects.OfType<Rng>().Count(value => !names.ContainsKey(value));
        if (unknown != 0) throw new InvalidOperationException("副本含未覆盖的随机对象");
        foreach (var pair in names)
            pair.Key.LoadFromSerializable(new Rng(Mix(seed, pair.Value)).ToSerializable());
        return new { resampled_rngs = names.Count, unknown_rngs = unknown, rng_resampled = true, draw_resampled = false, honest_world_acceptance = false };
    }
}
