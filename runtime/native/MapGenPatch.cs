// 原生地图实现由使用者的游戏程序集执行；宿主不重述路径剪枝算法。
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using HarmonyLib;
using MegaCrit.Sts2.Core.Map;

namespace Sts2Headless;

public static class MapGenPatch
{
    // 保留上游 Bootstrap 的接口，但不安装替换地图生成逻辑的补丁。
    public static void Install(Harmony harmony) { }

    public static List<List<MapPoint[]>> FindMatchingSegments(MapPoint point)
        => MapPathPruning.FindMatchingSegments(point);

    // 诊断摘要只序列化公开地图图结构；不参与地图生成或随机数消耗。
    public static string Digest(ActMap map)
    {
        var points = map.GetAllMapPoints().Append(map.StartingMapPoint).Append(map.BossMapPoint);
        if (map.SecondBossMapPoint != null) points = points.Append(map.SecondBossMapPoint);
        var rows = points.Distinct().OrderBy(p => p.coord.row).ThenBy(p => p.coord.col)
            .Select(p => new { column = p.coord.col, row = p.coord.row, kind = p.PointType.ToString(),
                children = p.Children.OrderBy(c => c.coord.row).ThenBy(c => c.coord.col)
                    .Select(c => new { column = c.coord.col, row = c.coord.row }).ToArray() });
        return Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(JsonSerializer.Serialize(rows))));
    }
}
