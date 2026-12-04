"""独立构建目录添加公开字段恢复接口；不改上游目录。"""

import difflib
import os
import shutil
from pathlib import Path

W = Path(__file__).resolve().parents[1]
SOURCE = W.parent / "combat-turn-preview/third_party/spire-mentor/sts2-rs"
DEST = Path(os.environ.get("AD_STRATEGIC_RUST_DEST", str(W / "out/strategic-rust/source")))
DEST.mkdir(parents=True, exist_ok=True)
if not (DEST / "Cargo.toml").exists():
    for path in SOURCE.iterdir():
        if path.name in {"target", ".git", ".venv", "fuzz", "benchmark-results"}:
            continue
        target = DEST / path.name
        if path.is_dir():
            shutil.copytree(
                path,
                target,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("target", "__pycache__"),
            )
        else:
            shutil.copyfile(path, target)
relative = "crates/sts2-py/src/run_manager.rs"
p = DEST / relative
original = (SOURCE / relative).read_text()
needle = "    /// Debug/coverage override mirroring the C# headless `set_player`\n"
methods = """    /// 当前药水基础掉率及普通/精英强制掉落标记，只读且不消耗随机数。
    #[getter]
    fn potion_reward_odds(&self) -> (f32, bool, bool) {
        let base = self.inner.run_state.potion_reward_odds.current_value;
        // 钩子分派接口要求可变借用；副本隔离其记账，实局不变。
        let mut normal = self.inner.run_state.clone();
        let mut elite = normal.clone();
        (base,
         sts2_core::run_effects::dispatch_should_force_potion_reward(&mut normal, sts2_core::runstate::RoomType::Monster),
         sts2_core::run_effects::dispatch_should_force_potion_reward(&mut elite, sts2_core::runstate::RoomType::Elite))
    }

    /// 诊断导入只恢复已公开药水基础概率。
    fn debug_restore_potion_reward_odds(&mut self, value: f32) -> PyResult<()> {
        if !value.is_finite() { return Err(PyValueError::new_err("potion odds must be finite")); }
        self.inner.run_state.potion_reward_odds.current_value = value;
        Ok(())
    }

    /// 恢复公开稀有牌修正值；不推进随机数或触发游戏效果。
    fn debug_restore_card_rarity_offset(&mut self, value: f32) -> PyResult<()> {
        if !value.is_finite() {
            return Err(PyValueError::new_err("card rarity offset must be finite"));
        }
        self.inner.run_state.card_rarity_odds.current_value = value;
        Ok(())
    }

    /// 恢复已公开遗物计数，不触发拾起效果。
    fn debug_restore_visible_relic_counters(&mut self, pairs: Vec<(String, i32)>) -> PyResult<()> {
        for (name, value) in pairs {
            let id = sts2_content::names::relic_id_from_str(&name)
                .ok_or_else(|| PyValueError::new_err(format!("unknown relic {name}")))?;
            let stored = if name == "SWORD_OF_STONE" { 5 - value } else { value };
            self.inner.run_state.relic_counters.insert(id, stored);
            if name == "WINGED_BOOTS" {
                self.inner.run_state.winged_boots_off_path_used = (3 - value).max(0) as u32;
            }
        }
        Ok(())
    }

    /// 恢复公开药水栏容量；必须在放回药水前调用。
    fn debug_restore_potion_capacity(&mut self, value: i32) -> PyResult<()> {
        if value < 0 {
            return Err(PyValueError::new_err("potion capacity must be nonnegative"));
        }
        self.inner.run_state.max_potion_slots = value;
        Ok(())
    }

"""
assert needle in original
updated = original.replace(needle, methods + needle, 1)
p.write_text(updated)
patch = (
    W.parent
    / "native-strategy/sim/patches/experimental/native-public-import-v4.patch"
)
patch.parent.mkdir(parents=True, exist_ok=True)
patch.write_text(
    "".join(
        difflib.unified_diff(
            original.splitlines(True),
            updated.splitlines(True),
            fromfile="a/" + relative,
            tofile="b/" + relative,
        )
    )
)
print(DEST, flush=True)
