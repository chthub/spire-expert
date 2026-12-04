"""完整求解证据只供当前用户重放，不进入模型messages。"""

from datagen.knowledge.combo.full_turns import _read_group, _save_group


def test_turn_evidence_directories_and_snapshot_are_private(tmp_path):
    root = tmp_path / "turns_evidence"
    root.mkdir(mode=0o755)
    data = {"spec": {"split": "train", "group_id": 7}, "rows": [{"metadata": {}}]}
    path = _save_group(tmp_path, data)
    assert root.stat().st_mode & 0o777 == 0o700
    assert path.parent.stat().st_mode & 0o777 == 0o700
    assert path.stat().st_mode & 0o777 == 0o600
    assert _read_group(path) == data
