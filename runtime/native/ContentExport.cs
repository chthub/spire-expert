// 在使用者本机调用现有模型目录接口；不读取反编译源码。
using System.Collections;
using System.Reflection;
using System.Text.Json;
using MegaCrit.Sts2.Core.Models;

namespace Sts2Headless;

public static class ContentExport
{
    static readonly string[] Fields = {
        "IsPlayable", "StartingHp", "StartingGold", "MaxEnergy", "BaseOrbSlotCount", "UnlocksAfterRunAs", "StartingDeck", "StartingRelics",
        "Index", "IsDefault", "BaseNumberOfRooms", "AllEncounters", "AllAncients", "AllEvents", "AllBossEncounters",
        "AllPossibleMonsters", "RoomType", "IsWeak", "Tags", "ShouldShowInCompendium", "IsStackable", "CanAfflictUnplayableCards",
        "PassiveVal", "EvokeVal", "Title", "Description", "SmartDescription", "SmartDescriptionLocKey", "LocTable", "GameInfoOptions", "CanonicalVars"
    };

    static object? Project(object? value)
    {
        if (value == null || value is string || value is bool || value is int || value is decimal || value is float || value is double) return value;
        if (value is Enum) return value.ToString();
        if (value is AbstractModel model) return model.Id.Entry;
        var type = value.GetType();
        if (type.FullName == "MegaCrit.Sts2.Core.Localization.LocString")
            return new { table = type.GetProperty("LocTable")!.GetValue(value), key = type.GetProperty("LocEntryKey")!.GetValue(value) };
        if (value is IEnumerable sequence)
        {
            var rows = new List<object?>();
            foreach (var item in sequence) rows.Add(Project(item));
            return rows;
        }
        var name = type.GetProperty("Name");
        var amount = type.GetProperty("BaseValue");
        if (name != null && amount != null) return new { name = name.GetValue(value), value = amount.GetValue(value) };
        return null;
    }

    static Dictionary<string, object?> Properties(AbstractModel model)
    {
        var output = new Dictionary<string, object?>();
        foreach (var name in Fields)
        {
            var property = model.GetType().GetProperty(name, BindingFlags.Instance | BindingFlags.Public);
            if (property == null) continue;
            try { output[name] = Project(property.GetValue(model)); }
            catch (Exception e) { output[name + "_error"] = e.GetBaseException().GetType().Name; }
        }
        return output;
    }

    static object MonsterMoves(MonsterModel canonical)
    {
        var monster = canonical.ToMutable();
        var method = monster.GetType().GetMethod("GenerateMoveStateMachine", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public)!;
        var machine = method.Invoke(monster, null)!;
        var states = (IDictionary)machine.GetType().GetProperty("States")!.GetValue(machine)!;
        var rows = new List<object>();
        foreach (DictionaryEntry state in states)
        {
            var value = state.Value!;
            var type = value.GetType();
            var intents = new List<object>();
            if (type.GetProperty("Intents")?.GetValue(value) is IEnumerable items)
                foreach (var intent in items)
                {
                    var fields = new Dictionary<string, object?> { ["type"] = intent.GetType().Name };
                    foreach (var property in intent.GetType().GetProperties(BindingFlags.Public | BindingFlags.Instance))
                        if (property.GetIndexParameters().Length == 0 && (property.PropertyType.IsPrimitive || property.PropertyType == typeof(decimal)))
                            try { fields[property.Name] = property.GetValue(intent); } catch { }
                    intents.Add(fields);
                }
            rows.Add(new { id = state.Key, intents, follow_up = type.GetProperty("FollowUpStateId")?.GetValue(value) });
        }
        return rows;
    }

    public static byte[] UiCapabilities(bool invokeMap = false)
    {
        var assembly = typeof(AbstractModel).Assembly;
        var types = assembly.GetTypes();
        var targets = new[] { ("NCombatUi", "OnCombatWon"), ("NTreasureRoomRelicCollection", "AnimateRelicAwards"), ("NRewardsScreen", "OnProceedButtonPressed"), ("NCrystalSphereScreen", "OnCellClicked"), ("NPotionPopup", "get_IsUsable"), ("NTreasureRoom", "OpenChest"), ("NMapScreen", "RecalculateTravelability") };
        var rows = new List<object>();
        foreach (var (name, method) in targets)
        {
            var type = types.Single(t => t.Name == name);
            var methods = type.GetMethods(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic).Where(m => m.Name == method).ToArray();
            object? instance = null;
            string? error = null;
            try { instance = type.GetProperty("Instance", BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic)?.GetValue(null); }
            catch (Exception e) { error = e.GetBaseException().GetType().Name; }
            string? invocation = null;
            if (invokeMap && name == "NMapScreen" && instance != null)
            {
                try { methods.Single(m => m.GetParameters().Length == 0).Invoke(instance, null); invocation = "returned"; }
                catch (Exception e) { invocation = e.GetBaseException().GetType().Name; }
            }
            var patches = methods.SelectMany(m => HarmonyLib.Harmony.GetPatchInfo(m)?.Prefixes.Select(p => p.PatchMethod.DeclaringType!.Name + "." + p.PatchMethod.Name) ?? Array.Empty<string>()).ToArray();
            rows.Add(new { type = name, method, overloads = methods.Length, instance_available = instance != null, prefix_patches = patches, instance_error = error, invocation });
        }
        var game = types.Single(t => t.Name == "NGame");
        object? gameInstance = null;
        try { gameInstance = game.GetProperty("Instance", BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic)?.GetValue(null); } catch { }
        return JsonSerializer.SerializeToUtf8Bytes(new { managed_game_instance_available = gameInstance != null, targets = rows });
    }

    public static byte[] Export()
    {
        var models = (IEnumerable<AbstractModel>)typeof(Catalog).GetMethod("AllModels", BindingFlags.Static | BindingFlags.NonPublic)!.Invoke(null, null)!;
        var attributes = typeof(Catalog).GetMethod("AddAttributes", BindingFlags.Static | BindingFlags.NonPublic)!;
        var rows = new List<Dictionary<string, object?>>();
        foreach (var model in models.OrderBy(m => m.Id.ToString(), StringComparer.Ordinal))
        {
            if (Environment.GetEnvironmentVariable("STS2_CONTENT_PROGRESS") == "1") Console.Error.WriteLine("[content] " + model.Id);
            var row = new Dictionary<string, object?> { ["id"] = model.Id.Entry, ["category"] = model.Id.Category, ["model_type"] = model.GetType().FullName };
            try { attributes.Invoke(null, new object[] { model, row }); }
            catch (Exception e) { row["export_error"] = e.GetBaseException().GetType().Name; }
            row["properties"] = Properties(model);
            if (model is MonsterModel monster)
                try { row["moves"] = MonsterMoves(monster); }
                catch (Exception e) { row["moves_error"] = e.GetBaseException().GetType().Name; }
            rows.Add(row);
        }
        return JsonSerializer.SerializeToUtf8Bytes(new { schema = "spire-local-content-v1", entities = rows });
    }
}
