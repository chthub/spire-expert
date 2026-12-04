using System;
using System.Collections.Generic;
using System.Linq;
using MegaCrit.Sts2.Core.Random;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Entities.Rngs;

namespace Sts2Headless;

// 只报告随机对象的覆盖数量；不导出真实种子、随机游标、随机数或牌序。
public static class NativeWorldInventory
{
    public static object Build(HeapSnapshot snapshot)
    {
        var known = new HashSet<Rng>(ReferenceEqualityComparer.Instance);
        var streams = new List<string>();
        foreach (var value in snapshot.LiveObjects.OfType<RunRngSet>())
            foreach (var type in Enum.GetValues<RunRngType>())
            {
                known.Add(value.GetRng(type));
                streams.Add("run/" + type);
            }
        foreach (var value in snapshot.LiveObjects.OfType<PlayerRngSet>())
            foreach (var type in Enum.GetValues<PlayerRngType>())
            {
                known.Add(value.GetRng(type));
                streams.Add("player/" + type);
            }
        known.Add(Rng.Chaotic);
        streams.Add("global/Chaotic");
        var captured = snapshot.LiveObjects.OfType<Rng>().ToArray();
        var owners = new Dictionary<string, int>();
        foreach (var owner in snapshot.LiveObjects)
            for (var type = owner.GetType(); type != null; type = type.BaseType)
                foreach (var field in type.GetFields(System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.DeclaredOnly))
                    if (field.FieldType == typeof(Rng) && field.GetValue(owner) is Rng rng && !known.Contains(rng))
                    {
                        string name = type.FullName + "/" + field.Name;
                        owners[name] = owners.GetValueOrDefault(name) + 1;
                    }
        return new {
            captured_rngs = captured.Length,
            named_rngs = known.Count,
            unnamed_rngs = captured.Count(value => !known.Contains(value)),
            named_streams = streams.OrderBy(value => value).ToArray(),
            unnamed_owners = owners,
            honest_world_acceptance = false,
        };
    }
}
