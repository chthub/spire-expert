"""在既有隔离源码增加已生成奖励页导入，不恢复随机流。"""
from pathlib import Path
import difflib

W=Path(__file__).resolve().parents[1]
SOURCE=W.parent/'combat-turn-preview/third_party/spire-mentor/sts2-rs'
DEST=W/'out/strategic-rust/source'

core='''
    /// 诊断恢复已公开、已经生成的奖励；保留原有空槽编号，不生成随机奖品。
    pub fn debug_restore_reward_menu(&mut self, items: Vec<Option<MenuReward>>) {
        self.debug_open_card_offer(&[], false, false, None);
        self.reward_menus = vec![items];
    }
'''
wire='''
/// 恢复已生成奖励页。只解析公开实例，不生成奖励或推进随机数。
pub fn restore_reward_menu(rm: &mut RunManager, value: &Value) -> GraftResult<()> {
    use sts2_core::run_manager::MenuReward;
    use sts2_core::runstate::{CardReward, RelicReward};
    let rows = value.as_array().ok_or("reward menu must be an array")?;
    let mut items = Vec::new();
    for row in rows {
        if row.is_null() { items.push(None); continue; }
        let kind = row["kind"].as_str().ok_or("reward kind is missing")?;
        let item = match kind {
            "CardReward" => MenuReward::Cards(CardReward::from_cards(&build_cards(&row["cards"], rm.run_state.game_version, "reward cards")?)),
            "SpecialCardReward" => MenuReward::Special(build_cards(&row["cards"], rm.run_state.game_version, "special reward")?),
            "PotionReward" => MenuReward::Potion(resolve_potion(row["id"].as_str().ok_or("potion id is missing")?).ok_or("unknown reward potion")?),
            "RelicReward" => {
                let id=resolve_relic_id(row["id"].as_str().ok_or("relic id is missing")?,rm.run_state.game_version).ok_or("unknown reward relic")?;
                MenuReward::Relic(RelicReward { relic_id:id,is_wax:row["is_wax"].as_bool().unwrap_or(false) })
            },
            "CardRemovalReward" => MenuReward::Remove(row["count"].as_u64().ok_or("removal count is missing")? as u32),
            _ => return Err(format!("unsupported reward kind {kind}")),
        };
        items.push(Some(item));
    }
    rm.debug_restore_reward_menu(items);
    Ok(())
}
'''
py='''
    /// 诊断导入已经生成的完整奖励页；金币在玩家快照中，不重复到账。
    fn debug_restore_reward_menu(&mut self, rows: &Bound<'_, PyAny>) -> PyResult<()> {
        let rows: serde_json::Value = pythonize::depythonize(rows)?;
        sts2_wire::graft::restore_reward_menu(&mut self.inner, &rows).map_err(graft_err)
    }
'''
changes=[('crates/sts2-core/src/run_manager/reward_menu.rs','impl RunManager {','impl RunManager {'+core),
         ('crates/sts2-wire/src/graft.rs','pub fn queue_card_grant(',wire+'\npub fn queue_card_grant('),
         ('crates/sts2-py/src/run_manager.rs','    /// Debug/coverage override mirroring the C# headless `set_player`\n',py+'\n    /// Debug/coverage override mirroring the C# headless `set_player`\n')]
for relative,needle,replacement in changes:
    path=DEST/relative
    text=path.read_text()
    if ('pub fn restore_reward_menu(' in text if 'graft.rs' in relative else 'fn debug_restore_reward_menu(' in text):
        continue
    assert needle in text, relative
    path.write_text(text.replace(needle,replacement,1))
parts=[]
for relative in [item[0] for item in changes]:
    before=(SOURCE/relative).read_text()
    after=(DEST/relative).read_text()
    parts.extend(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile='a/'+relative,tofile='b/'+relative))
patch=W.parent/'native-strategy/sim/patches/experimental/native-public-import-v5.patch'
patch.write_text(''.join(parts))
print(patch,flush=True)
