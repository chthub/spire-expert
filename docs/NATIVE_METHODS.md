# Native host boundaries

The host loads the user's own game assembly. Project-owned files provide reflection, tool/state projection, local export and process integration. Game binaries and decompiled method bodies are not distributed. The external AlphaDefect dependency is pinned to commit `800db3039162647bf0ad13ed379f155cc5806f5f`; obtain it separately under its MIT license. See [NOTICE](../NOTICE.md) and [host build instructions](NATIVE_HOST.md).

## Seven UI-related entry points

These paths currently retain the pinned external implementation. Direct replacement by the game's UI entry points is incomplete: reflection can locate the methods, but the headless process lacks the necessary live scene objects. An attempted call on a placeholder map scene raised a null-reference error. Do not infer that locating a method makes its UI flow callable.

| External host entry | Game UI boundary to replace it |
| --- | --- |
| `RunSession.AfterChoice` | `NRewardsScreen.OnProceedButtonPressed` |
| `RunSession.CrystalSphereDecision` | `NCrystalSphereScreen.OnCellClicked` |
| `RunSession.TreasureDecision` | `NTreasureRoom.OpenChest` |
| `RunSession.UsablePotions` | `NPotionPopup.IsUsable` |
| `RunSessionMap.Travelable` | `NMapScreen.RecalculateTravelability` |
| `UiFlows.OnCombatWon` | `NCombatUi.OnCombatWon` |
| `UiFlows.OnRelicsAwarded` | `NTreasureRoomRelicCollection.AnimateRelicAwards` |

The original external map-pruning implementation is excluded from compilation. `runtime/native/MapGenPatch.cs` delegates to the game's map API. The UI limitations above remain separate from that completed map replacement. `python -m release_tools.native_ui_probe --help` describes the optional local capability probe; it requires game resources.
