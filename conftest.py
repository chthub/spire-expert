"""无游戏环境先运行已核对的离线集合；外部资源测试在导入前分流。"""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parent


def pytest_addoption(parser):
    parser.addoption("--with-game", action="store_true", help="启用自备游戏、数据库与外部夹具测试")
    parser.addoption("--with-model", action="store_true", help="启用模型资源测试")
    parser.addoption("--with-artifacts", action="store_true", help="启用历史训练/评测产物测试")


def pytest_ignore_collect(collection_path, config):
    relative = collection_path.relative_to(ROOT)
    if any(p in {".work", "runtime", "train", "rl", "datagen", "local", "third_party"} for p in relative.parts):
        return True
    if relative.parts[0] != "tests" or collection_path.suffix != ".py":
        return None
    names = json.loads((ROOT / "configs/offline-tests.json").read_text())
    if collection_path.name in names:
        return None
    return not config.getoption("--with-game")


def pytest_collection_modifyitems(config, items):
    offline = set(json.loads((ROOT / "configs/offline-tests.json").read_text()))
    for item in items:
        if item.path.name not in offline:
            item.add_marker(pytest.mark.external)
            if item.path.name.startswith(("test_combat", "test_harness", "test_game", "test_env", "test_map", "test_native", "test_reward", "test_event")):
                item.add_marker(pytest.mark.game)
        name = item.path.name
        if name in {"test_display_context.py", "test_render_audit.py"} or name == "test_native_entity_localization.py" and item.originalname == "test_boss_mechanic_label_is_localized_only_in_chinese":
            item.add_marker(pytest.mark.game)
        if name == "test_sft_knowledge_transfer.py":
            item.add_marker(pytest.mark.artifact)
        if name == "test_input_metrics.py" and item.originalname == "test_local_qwen_counter_uses_chat_template":
            item.add_marker(pytest.mark.model)
        for marker, option, reason in [
            ("game", "--with-game", "需自备游戏内容数据库与模拟器"),
            ("model", "--with-model", "需自备 tokenizer/模型资源"),
            ("artifact", "--with-artifacts", "需自备历史训练评测产物"),
        ]:
            if item.get_closest_marker(marker) and not config.getoption(option):
                item.add_marker(pytest.mark.skip(reason=reason))
