using System.Collections;
using System.Text.Json.Nodes;
using System.Reflection;
using System.Runtime.Loader;
using System.Runtime.CompilerServices;
using System.Text.Json;
using HarmonyLib;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves;

namespace Sts2Headless;

// Evaluation-only instrumentation. No game rule, RNG, policy or upstream file is changed.
public static class CombatBridge
{
    static string? CapturePath => Environment.GetEnvironmentVariable("AD_CAPTURE_PATH");
    static int nextId;
    static CombatRoom? active;
    static int activeId;
    static bool installed;
    static object? exporter;
    static Type? exporterType;
    static CombatSpec? pendingSpec;
    static CombatRoom? lastWonRoom;

    public static void PreparePractice(CombatSpec spec) => pendingSpec = spec;

    static void RestoreContext(CombatRoom room, RunState state)
    {
        if (pendingSpec is not {} spec) return;
        pendingSpec = null;
        if (spec.History is {} history)
        {
            var field = typeof(RunState).GetField("_mapPointHistory", BindingFlags.NonPublic | BindingFlags.Instance)!;
            var replacement = (IList)JsonSerializer.Deserialize(history.GetRawText(), field.FieldType, JsonSerializationUtility.Options)!;
            var target = (IList)field.GetValue(state)!;
            target.Clear();
            foreach (var act in replacement) target.Add(act);
        }
        if (spec.Floor is {} floor && state.TotalFloor != floor)
            throw new InvalidOperationException($"Restored floor mismatch: {state.TotalFloor} != {floor}");
        if (spec.RoomId is {} roomId)
            typeof(AbstractRoom).GetProperty("Id")!.SetValue(room, roomId);
        if (spec.NextRoomId is {} next)
            typeof(RunState).GetProperty("NextRoomId")!.SetValue(state, next);
        if (spec.ParentEvent != null)
            typeof(CombatRoom).GetProperty("ParentEventId")!.SetValue(room, new MegaCrit.Sts2.Core.Models.ModelId("EVENT", spec.ParentEvent));
        if (spec.PlayerSnapshot is {} saved)
        {
            using var parsed = JsonDocument.Parse(saved);
            if (parsed.RootElement.TryGetProperty("base_orb_slot_count", out var slots))
                state.Players[0].BaseOrbSlotCount = slots.GetInt32();
            if (!JsonNode.DeepEquals(JsonNode.Parse(saved), JsonNode.Parse(Snapshot.Player(state.Players[0]))))
                throw new InvalidOperationException("Player save did not round-trip exactly before room entry");
        }
    }
    static readonly object gate = new();
    static readonly JsonSerializerOptions Json = new() { PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower };

    public static void Install()
    {
        if (installed) return;
        installed = true;
        new Harmony("alphadefect.combat.comparison.capture").Patch(
            AccessTools.Method(typeof(RunManager), "EnterRoomInternal"),
            prefix: new HarmonyMethod(typeof(CombatBridge), nameof(BeforeEnter)));
        CombatManager.Instance.CombatWon += room => { lastWonRoom = room; Finish(room, true); };
    }

    static void Write(object value)
    {
        if (CapturePath is not {} path) return;
        lock (gate) File.AppendAllText(path, JsonSerializer.Serialize(value, Json) + "\n");
    }

    static void BeforeEnter(AbstractRoom room, bool isRestoringRoomStackBase)
    {
        if (room is not CombatRoom __instance || isRestoringRoomStackBase) return;
        var runState = RunManager.Instance.DebugOnlyGetState();
        if (runState == null) return;
        RestoreContext(__instance, runState);
        lastWonRoom = null;
        if (CapturePath == null) return;
        if (active != null) throw new InvalidOperationException("An earlier captured battle has no outcome");
        var me = runState.Players[0];
        active = __instance;
        activeId = nextId++;
        Write(new {
            kind = "entry", index = activeId,
            character = me.Character.Id.Entry, act = runState.CurrentActIndex,
            floor = runState.TotalFloor, room = __instance.RoomType.ToString(),
            encounter = __instance.Encounter.Id.Entry,
            parent_event = __instance.ParentEventId?.Entry,
            room_stack_depth = runState.CurrentRoomCount + 1,
            room_id = __instance.Id, next_room_id = runState.NextRoomId,
            pre_finished = __instance.IsPreFinished,
            hp = me.Creature.CurrentHp, max_hp = me.Creature.MaxHp,
            player_snapshot = Snapshot.Player(me),
            full_player_save = JsonSerializer.SerializeToElement(me.ToSerializable(), JsonSerializationUtility.Options),
            history = JsonSerializer.SerializeToElement(runState.MapPointHistory.Select(a => a.ToList()).ToList(), JsonSerializationUtility.Options),
            encounter_state = __instance.Encounter.SaveCustomState(),
        });
    }

    static void Finish(CombatRoom room, bool won)
    {
        if (CapturePath == null || !ReferenceEquals(room, active)) return;
        var player = room.CombatState.Players[0];
        bool timedOut = room.Encounter is MegaCrit.Sts2.Core.Models.Encounters.BattlewornDummyEventEncounter { RanOutOfTime: true };
        Write(new { kind = "outcome", index = activeId, won = won && !timedOut, timed_out = timedOut,
            hp = player.Creature.IsDead ? 0 : player.Creature.CurrentHp,
            max_hp = player.Creature.MaxHp, rounds = room.CombatState.RoundNumber,
            player_snapshot = Snapshot.Player(player) });
        active = null;
    }

    public static byte[] Poll()
    {
        if (active != null && active.CombatState.Players.FirstOrDefault()?.Creature.IsDead == true)
            Finish(active, false);
        return JsonSerializer.SerializeToUtf8Bytes(new { next_id = nextId, active_id = active == null ? (int?)null : activeId });
    }

    public static byte[] Status()
    {
        Pump.Instance.RunUntilIdle();
        var state = RunSession.State;
        var me = state.Players[0];
        var room = state.CurrentRoom as CombatRoom;
        bool timedOut = room?.Encounter is MegaCrit.Sts2.Core.Models.Encounters.BattlewornDummyEventEncounter { RanOutOfTime: true };
        return JsonSerializer.SerializeToUtf8Bytes(new {
            hp = me.Creature.IsDead ? 0 : me.Creature.CurrentHp,
            max_hp = me.Creature.MaxHp, dead = me.Creature.IsDead,
            won_event_fired = room != null && ReferenceEquals(room, lastWonRoom),
            won = room != null && ReferenceEquals(room, lastWonRoom) && !timedOut,
            timed_out = timedOut, in_progress = CombatManager.Instance.IsInProgress,
            rounds = room?.CombatState.RoundNumber ?? 0,
            player_snapshot = Snapshot.Player(me),
        }, Json);
    }

    public static byte[] Board(RunSession run, Decision? decision)
    {
        // Use the already validated Sts2Headless exporter, sharing ONLY the
        // game's assemblies. Its Main/bootstrap/actions are never invoked.
        if (exporter == null)
        {
            var ctx = new AssemblyLoadContext("read_only_native_exporter", false);
            ctx.Resolving += (_, name) => AssemblyLoadContext.Default.Assemblies.FirstOrDefault(a => a.GetName().Name == name.Name);
            var dll = Environment.GetEnvironmentVariable("AD_EXPORTER_DLL") ?? throw new ArgumentException("AD_EXPORTER_DLL required");
            var asm = ctx.LoadFromAssemblyPath(dll);
            exporterType = asm.GetType("Sts2Headless.RunSimulator", true)!;
            exporter = RuntimeHelpers.GetUninitializedObject(exporterType);
        }
        exporterType!.GetField("_runState", BindingFlags.NonPublic | BindingFlags.Instance)!.SetValue(exporter, RunSession.State);
        var me = RunSession.State.Players[0];
        var board = (Dictionary<string, object?>)exporterType.GetMethod("CombatPlayState", BindingFlags.NonPublic | BindingFlags.Instance)!.Invoke(exporter, new object[] { me })!;
        var serializeCard = exporterType.GetMethod("SerializeCombatCard", BindingFlags.NonPublic | BindingFlags.Instance)!;
        object? Card(MegaCrit.Sts2.Core.Models.CardModel c, int i) => serializeCard.Invoke(exporter, new object?[] { c, i, me.PlayerCombatState, false });
        board["master_deck"] = me.Deck.Cards.Select(Card).ToList();
        board["act"] = RunSession.State.CurrentActIndex + 1;
        if (decision?.Kind == DecisionKind.CardSelect && run.Selecting is {} pc)
            board["native_choice"] = new {
                cards = pc.Options.Select(Card).ToList(), min_select = pc.Min, max_select = pc.Max,
                cancelable = pc.Cancelable, selected = run.SelectedIndices.ToArray(),
                source = pc.Info?.Method, prompt_key = pc.Info?.PromptKey,
                source_model = pc.Info?.Source?.Id.Entry,
            };
        return JsonSerializer.SerializeToUtf8Bytes(board, Json);
    }
}
