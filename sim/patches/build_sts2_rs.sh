#!/usr/bin/env bash
# 在固定上游提交按 series 顺序应用登记补丁，并在项目 .venv 内进行 CPU 构建。
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
# STS2_UPSTREAM_DIR 仅供在隔离副本上检查／应用补丁；build 模式始终使用仓库内上游目录。
UPSTREAM=${STS2_UPSTREAM_DIR:-"$ROOT/third_party/spire-mentor"}
SERIES="$ROOT/sim/patches/series"
PIN=66979787682481dfd0277900e15e64e37ff57afb
MODE=${1:-build}
case "$MODE" in build|--check|--apply-only) ;; *) echo "用法: bash sim/patches/build_sts2_rs.sh [--check|--apply-only]" >&2; exit 2 ;; esac
if [[ "$MODE" == build && "$UPSTREAM" != "$ROOT/third_party/spire-mentor" ]]; then
    echo 'build 模式不接受 STS2_UPSTREAM_DIR；隔离副本只能 --check 或 --apply-only。' >&2; exit 2
fi
cd "$ROOT"
command -v uv >/dev/null
command -v git >/dev/null
# 不执行 uv sync；检查与应用也不会改动索引、提交或未登记源码。
uv run --no-sync python - "$UPSTREAM" "$SERIES" "$PIN" "$MODE" <<'PY'
import pathlib
import subprocess
import sys
import tempfile

repo, series = map(pathlib.Path, sys.argv[1:3])
pin, mode = sys.argv[3:]
names = [line.strip() for line in series.read_text().splitlines()
         if line.strip() and not line.lstrip().startswith('#')]
patches = [series.parent / name for name in names]

def git(*args, cwd=repo, **kwargs):
    return subprocess.check_output(['git', *args], cwd=cwd, **kwargs)

def fail(message):
    raise SystemExit('补丁检查失败: ' + message)

if not patches or any(not p.is_file() for p in patches):
    fail('series 为空或列出的补丁文件不存在')
if git('rev-parse', 'HEAD').decode().strip() != pin:
    fail('上游 HEAD 必须为 ' + pin)
touched = []
for patch in patches:
    for line in git('apply', '--numstat', str(patch)).decode().splitlines():
        path = line.split('\t', 2)[2]
        if path in touched:
            fail(f'{path} 被多个补丁修改；series 要求各补丁文件互不重叠')
        touched.append(path)
changed = set(git('diff', 'HEAD', '--name-only', '-z').decode().split('\0')) - {''}
untracked = set(git('ls-files', '--others', '--exclude-standard', '-z').decode().split('\0')) - {''}
unknown = (changed | untracked) - set(touched)
if unknown:
    fail('存在登记补丁以外的源码修改或未登记文件: ' + ', '.join(sorted(unknown)))

def read(root, path):
    target = root / path
    return target.read_bytes() if target.is_file() else None

with tempfile.TemporaryDirectory(prefix='sts2-patch-check-') as tmp:
    staging = pathlib.Path(tmp)
    subprocess.check_call(['git', 'init', '-q', str(staging)])
    for path in touched:
        try:
            original = git('show', f'{pin}:{path}', stderr=subprocess.DEVNULL)
        except subprocess.CalledProcessError:
            continue  # 补丁新增的文件
        target = staging / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(original)
    # 依次记录前缀状态：0 个补丁、前 1 个、……、全部。
    states = [{path: read(staging, path) for path in touched}]
    for patch in patches:
        git('apply', '--check', str(patch), cwd=staging)
        git('apply', str(patch), cwd=staging)
        states.append({path: read(staging, path) for path in touched})
    current = {path: read(repo, path) for path in touched}
    matches = [k for k, state in enumerate(states) if state == current]
    if not matches:
        fail('上游工作区与补丁序列的任何前缀都不一致（部分应用或额外修改）；请人工检查，脚本不会 reset/覆盖')
    applied = max(matches)
    remaining = patches[applied:]
    if not remaining:
        print(f'补丁序列 {len(patches)} 个已完整应用，可重复构建。')
    elif mode == '--check':
        print(f'已应用前 {applied} 个补丁，其余可干净应用: ' + ', '.join(p.name for p in remaining))
    else:
        for patch in remaining:
            git('apply', '--check', str(patch))
            git('apply', str(patch))
            print('补丁已应用:', patch.name)
PY
[[ "$MODE" == build ]] || exit 0
[[ -x "$ROOT/.venv/bin/python" ]] || { echo '缺少项目 .venv；请先按根 README 初始化环境。' >&2; exit 1; }
# 显式使用已安装的工具链；不自动下载 Rust，不启用 PGO，不运行 GPU/模型。
rustup run 1.99.1 rustc --version
export RUSTUP_TOOLCHAIN=1.99.1
export VIRTUAL_ENV="$ROOT/.venv"
export PYO3_PYTHON="$ROOT/.venv/bin/python"
export CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-8}
export SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt
RS="$UPSTREAM/sts2-rs"
STAMP="$UPSTREAM/sts2-pycli/scripts/uv_stamp_wheel.py"
KEY=$(uv run --no-sync python "$STAMP" key "$RS")
# 已安装的同源码产物直接复用，避免并行会话或重复调用导致无谓 LTO。
if uv run --no-sync python - "$RS" <<'PY'
import sys
try:
    import sts2_rs
    fresh = sts2_rs.src_hash() == sts2_rs.recompute_src_hash(sys.argv[1])
    fresh = fresh and 'excluded_events' in sts2_rs.RunManager.__text_signature__
except (ImportError, AttributeError):
    fresh = False
sys.exit(0 if fresh else 1)
PY
then
    echo '当前扩展与全部 Rust 源码一致，复用已编译产物。'
else
    # --uv 使 maturin 使用 uv 安装，不调用 pip；不同步其他包。
    uv tool run --from 'maturin==1.16.0' maturin develop --release --locked --uv --manifest-path "$RS/crates/sts2-py/Cargo.toml"
fi
# 复用上游的 cache-key/src_hash 双校验：构建期间源码变化会拒绝 stamp。
uv run --no-sync python "$STAMP" stamp "$RS" "$KEY"
# 验证 editable 的实际安装计划；仅 dry-run，不执行 sync。
uv run --no-sync python - "$STAMP" "$RS" <<'PY'
import glob
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tomllib
import sts2_rs

helpers = runpy.run_path(sys.argv[1])
sync_help = subprocess.check_output(['uv', 'sync', '--help'], text=True)
if '--dry-run' in sync_help:
    command = ['uv', 'sync', '--frozen', '--inexact', '--dry-run']
else:
    version = subprocess.check_output(['uv', '--version'], text=True).strip()
    if version != 'uv 0.5.28':
        raise SystemExit('当前 uv 不支持 sync --dry-run，且不在已验证的兼容版本中: ' + version)
    # uv 0.5.28 的 glob 不越过包目录；上游 stamp 脚本按新版 uv 计算全工作区。
    # 全源码的构建前/后 key 与 src_hash 已由上一步验证，这里只换算安装器的旧 key。
    package = Path(sys.argv[2]) / 'crates' / 'sts2-py'
    keys = tomllib.loads((package / 'pyproject.toml').read_text())['tool']['uv']['cache-keys']
    newest = 0
    for key in keys:
        pattern = key if isinstance(key, str) else key['file']
        has_glob = any(c in pattern for c in '*?[')
        if has_glob and '..' in Path(pattern).parts:
            continue
        paths = glob.glob(pattern, root_dir=package, recursive=True, include_hidden=True) if has_glob else [pattern]
        for relative in paths:
            path = package / relative
            if path.is_file():
                newest = max(newest, helpers['_key_time_ns'](path.stat()))
    if not newest:
        raise SystemExit('uv 0.5.28 cache-key 为空，拒绝登记')
    record = Path(sts2_rs.__file__).parent.parent / 'sts2_rs-0.0.1.dist-info' / 'uv_cache.json'
    temporary = record.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(dict(timestamp=dict(secs_since_epoch=newest // 10**9,
                                                       nanos_since_epoch=newest % 10**9),
                                         commit=None, tags=None)))
    temporary.replace(record)
    print('uv 0.5.28: 已按旧版 glob 规则登记 cache-key；全源码 src_hash 已校验。')
    # 与 sync 使用同一 editable freshness 检查；不解析或同步根项目的其他依赖。
    command = ['uv', 'pip', 'install', '--python', sys.executable, '--dry-run', '--no-deps', '--editable', str(package)]
result = subprocess.run(command, capture_output=True, text=True)
print(result.stdout + result.stderr, end='')
if result.returncode:
    raise SystemExit('uv 安装计划检查失败，exit=' + str(result.returncode))
reason = helpers['planned_sts2_rs_change'](result.stdout + result.stderr)
if reason:
    raise SystemExit('构建完成，但 uv 仍计划替换 sts2-rs: ' + reason)
sts2_rs.RunManager(game_version='v0.111.0', excluded_events=['TRASH_HEAP'])
print('src_hash:', sts2_rs.src_hash())
print('RunManager', sts2_rs.RunManager.__text_signature__)
print('CPU 构建完成；uv sync 不会替换当前 sts2_rs。')
PY
