"""已完成波次可提前压缩，未完成权重不打包，也不提前发布。"""

import tarfile

import pytest

from train.sft import unified_curve_publish as publisher
from train.sft.unified_curve_protocol import dump


def fixture_root(root, monkeypatch):
    monkeypatch.setattr(publisher, "LOCAL", root)
    (root / "key").write_text("fixture-secret-token")
    dump(root / "models.json", [{"id": "one"}, {"id": "pending"}])
    dump(root / "summary.json", {"records": {"one": {}}})
    for ident in ("initial", "one"):
        path = root / ident
        path.mkdir()
        dump(path / "payload.json", {"id": ident})


def test_only_completed_archived_without_publication(tmp_path, monkeypatch):
    fixture_root(tmp_path, monkeypatch)

    def no_publish(*args, **kwargs):
        raise AssertionError("阶段压缩不能发布")

    monkeypatch.setattr(publisher, "publish", no_publish)
    publisher.main(completed_only=True)
    stage = tmp_path / "archive-stage"
    assert not (stage / "pending.tar.gz").exists()
    with tarfile.open(stage / "one.tar.gz") as archive:
        assert archive.getnames() == ["one/payload.json"]
    assert (stage / "initial.tar.gz").exists()


def test_secret_rejected_before_final_archive(tmp_path, monkeypatch):
    fixture_root(tmp_path, monkeypatch)
    (tmp_path / "initial/payload.json").write_text("fixture-secret-token")
    with pytest.raises(ValueError, match="密钥"):
        publisher.main(completed_only=True)
    assert not (tmp_path / "archive-stage/initial.tar.gz").exists()
