// 只读统计：不改变游戏动作、随机流或结算。
using System.Text.Json;
using HarmonyLib;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Potions;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Combat;

namespace Sts2Headless;
public static class MixedAudit
{
    static readonly List<object> events = new();
    static void Add(Player __instance, PotionModel potion, PotionProcureResult __result)
    {
        events.Add(new { kind="procure", id=potion.Id.Entry, success=__result.success,
            reason=__result.failureReason.ToString() });
    }
    static void Discard(PotionModel __instance) => events.Add(new {kind="discard",id=__instance.Id.Entry});
    static void Use(PotionModel __instance) => events.Add(new {kind="use",id=__instance.Id.Entry});
    static void Manual(PotionModel __instance) => events.Add(new {kind="manual",id=__instance.Id.Entry});
    public static void Install()
    {
        var h = new Harmony("alphadefect.mixed.audit");
        h.Patch(AccessTools.Method(typeof(Player),"AddPotionInternal"), postfix:new HarmonyMethod(typeof(MixedAudit),nameof(Add)));
        h.Patch(AccessTools.Method(typeof(PotionModel),"Discard"), prefix:new HarmonyMethod(typeof(MixedAudit),nameof(Discard)));
        h.Patch(AccessTools.Method(typeof(PotionModel),"RemoveBeforeUse"), prefix:new HarmonyMethod(typeof(MixedAudit),nameof(Use)));
        h.Patch(AccessTools.Method(typeof(PotionModel),"EnqueueManualUse"), prefix:new HarmonyMethod(typeof(MixedAudit),nameof(Manual)));
    }
    public static byte[] Read()
    {
        Pump.Instance.RunUntilIdle();
        var s=RunSession.State; var p=s.Players[0]; var room=s.CurrentRoom;
        var result=JsonSerializer.SerializeToUtf8Bytes(new {
            act=s.CurrentActIndex, floor=s.TotalFloor,
            room=room?.RoomType.ToString(), encounter=(room as CombatRoom)?.Encounter.Id.Entry,
            parent_event=(room as CombatRoom)?.ParentEventId?.Entry,
            room_id=room?.Id, in_combat=CombatManager.Instance.IsInProgress,
            round=(room as CombatRoom)?.CombatState.RoundNumber ?? 0,
            player=JsonSerializer.Deserialize<JsonElement>(Snapshot.Player(p)),
            reward_potions=RewardsFlow.Pending?.Set.Rewards.OfType<MegaCrit.Sts2.Core.Rewards.PotionReward>()
                .Where(r => !r.SuccessfullySelected).Select(r => r.Potion?.Id.Entry).ToArray() ?? Array.Empty<string?>(),
            events=events.ToArray(),
        });
        events.Clear(); return result;
    }
}
