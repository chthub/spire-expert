using System.Diagnostics;
using System.Reflection;
using System.Text.Json;
using MegaCrit.Sts2.Core.Combat;

namespace Sts2Headless;

/// <summary>仅独立复制宿主使用：在现有中途状态测真CS Capture/Fork，既不建新主局也不应用搜索结果。</summary>
public static class CopySolverBench
{
    const BindingFlags Any = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static | BindingFlags.Instance;
    static Assembly? _assembly;
    static object Static(Type type, string name, params object?[] args) => type.GetMethods(Any).Single(m => m.Name == name && m.GetParameters().Length == args.Length).Invoke(null, args)!;

    static Assembly Initialize()
    {
        if (_assembly != null) return _assembly;
        var assembly = (Assembly)typeof(SolverHarness).GetMethod("LoadSolver", Any)!.Invoke(null, null)!;
        Type T(string name) => assembly.GetType("CombatSolver." + name, throwOnError: true)!;
        string logDir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "cs-copy-logs");
        Directory.CreateDirectory(logDir);
        var logger = Activator.CreateInstance(T("CombatSolverLog"), Any, null, new object[] { logDir }, null);
        T("Entry").GetProperty("Logger", Any)!.SetValue(null, logger);
        T("SolverController").GetProperty("DisplayServerNameProvider", Any)!.SetValue(null, (Func<string>)(() => "native-copy-benchmark"));
        var method = typeof(MegaCrit.Sts2.Core.Nodes.NGame).GetMethod("IsMainThread", Any)!;
        var harmony = new HarmonyLib.Harmony("native-runtime.copy-solver-benchmark");
        harmony.Unpatch(method, HarmonyLib.HarmonyPatchType.All, "*");
        // 沿用v0.111 SolverHarness对测试专用能力名称的兜底，只影响显示名。
        harmony.Patch(typeof(MegaCrit.Sts2.Core.Localization.LocTable).GetMethod("GetRawText", Any, new[] { typeof(string) })!,
            finalizer: new HarmonyLib.HarmonyMethod(typeof(SolverHarness).GetMethod("MissingLocAsKey", Any)!));
        typeof(MegaCrit.Sts2.Core.Nodes.NGame).GetField("_mainThreadId", Any)!.SetValue(null, Environment.CurrentManagedThreadId);
        _assembly = assembly;
        return assembly;
    }

    static void Set(object value, string name, object? fieldValue) => value.GetType().GetField("<" + name + ">k__BackingField", Any)!.SetValue(value, fieldValue);
    static object? Get(object value, string name) => value.GetType().GetProperty(name, Any)!.GetValue(value);

    public static byte[] Rollout()
    {
        var data = new Dictionary<string, object?> { ["route"] = "CombatSolver-fast", ["hard_timeout_s"] = 90 };
        try
        {
            var assembly = Initialize();
            Type T(string name) => assembly.GetType("CombatSolver." + name, true)!;
            var combat = CombatManager.Instance.DebugOnlyGetState() ?? throw new InvalidOperationException("当前没有战斗");
            var clock = Stopwatch.StartNew();
            var root = Static(T("CombatRootSnapshot"), "Capture", combat, false);
            data["capture_ms"] = clock.Elapsed.TotalMilliseconds;
            var names = Static(T("SolverDisplayNames"), "Capture", combat);
            var damage = Static(T("BattleDamageTracker"), "Observe", combat);
            var settings = Static(T("SolverSettings"), "Capture");
            var policy = Static(T("SolverController"), "CaptureSearchPolicy", settings, combat, false, null, null);
            var profile = Activator.CreateInstance(T("SolverSearchProfile"), Any, null, new object[] { 20, 20000, 16, 8, 12, 3600000 }, null)!;
            Set(policy, "Profile", profile);
            Set(policy, "BudgetOverrideMilliseconds", (int?)3600000);
            Set(policy, "MaxDegreeOfParallelism", 1);
            Set(policy, "FixedBudget", false);
            Set(policy, "UseBeamWidthPortfolio", true);
            Set(policy, "AcceptableBattleHpLoss", 0);
            Set(policy, "StopAtAcceptableBattleHpLoss", true);
            Set(policy, "IgnoreLongTermRewards", true);
            data["profile"] = profile.ToString();
            data["potion_policy"] = Get(policy, "PotionPolicy")?.ToString();
            using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(90));
            clock.Restart();
            var result = Static(T("CombatSearchCoordinator"), "Solve", root, names, damage, policy, cts.Token, null);
            data["rollout_ms"] = clock.Elapsed.TotalMilliseconds;
            var snapshot = Get(result, "Snapshot")!;
            bool dead = (bool)Get(snapshot, "PlayerDead")!, won = (bool)Get(snapshot, "AllEnemiesDead")!;
            data["completed"] = dead || won;
            data["player_dead"] = dead;
            data["won"] = won && !dead;
            data["player_hp"] = Get(snapshot, "PlayerHp");
            data["enemy_hp"] = Get(snapshot, "EnemyHp");
            data["boundary"] = Get(snapshot, "BoundaryReason")?.ToString();
            data["expanded_nodes"] = Get(result, "TotalExpandedNodes");
            data["ok"] = true;
        }
        catch (Exception error)
        {
            data["ok"] = false;
            data["error"] = error.GetBaseException().ToString();
        }
        return JsonSerializer.SerializeToUtf8Bytes(data);
    }

    public static byte[] Run()
    {
        var data = new Dictionary<string, object?> { ["route"] = "CombatSolver.Capture/ForkSimulator", ["same_process"] = true };
        var clock = Stopwatch.StartNew();
        try
        {
            var assembly = Initialize();
            data["initialize_ms"] = clock.Elapsed.TotalMilliseconds;
            data["assembly"] = assembly.FullName;
            data["assembly_path"] = assembly.Location;
            var combat = CombatManager.Instance.DebugOnlyGetState() ?? throw new InvalidOperationException("当前没有战斗");
            clock.Restart();
            object root = Static(assembly.GetType("CombatSolver.CombatRootSnapshot", true)!, "Capture", combat, false);
            data["capture_ms"] = clock.Elapsed.TotalMilliseconds;
            var forkMethod = root.GetType().GetMethod("ForkSimulator", Any)!;
            var times = new List<double>();
            object? fork = null;
            for (int i = 0; i < 32; i++)
            {
                clock.Restart();
                fork = forkMethod.Invoke(root, null)!;
                times.Add(clock.Elapsed.TotalMilliseconds);
            }
            data["fork_ms"] = times;
            var state = fork!.GetType().GetProperty("State", Any)!.GetValue(fork)!;
            data["fork_type"] = fork.GetType().FullName;
            data["state_type"] = state.GetType().FullName;
            data["combat_type"] = state.GetType().GetProperty("CombatState", Any)!.GetValue(state)!.GetType().FullName;
            data["ok"] = true;
        }
        catch (Exception error)
        {
            data["ok"] = false;
            data["error"] = error.GetBaseException().ToString();
        }
        return JsonSerializer.SerializeToUtf8Bytes(data);
    }
}
