"""只读运行时缓存：逐文件SHA核对，不改DLL、配置或挂载后的绝对路径。"""

from release_config import path as release_path
import hashlib
import json
import shutil
from pathlib import Path

W=release_path('STRATEGIC_TEACHER_LOCAL_RUNTIME_LOCAL_ALPHADEFECT', 'local/alphadefect')
ROOT=release_path('STRATEGIC_TEACHER_LOCAL_RUNTIME_LOCAL_LOCAL_STRATEGIC_RUNTIME_CACHE', 'local/local-strategic-runtime-cache')
SOURCES=[release_path('STRATEGIC_TEACHER_LOCAL_RUNTIME_LOCAL_DOTNET', 'local/dotnet'),W/'out/game',W/'out/strategic-host-v8']


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def main():
    mapping=[]
    for source in SOURCES:
        target=ROOT/('dotnet-runtime' if source.name=='dotnet' else source.name)
        target.mkdir(parents=True,exist_ok=True)
        hashes=[]
        paths=([source/'dotnet',*(source/'host').rglob('*'),*(source/'shared').rglob('*')] if source.name=='dotnet' else source.rglob('*'))
        for path in sorted(paths):
            if not path.is_file():continue
            rel=path.relative_to(source)
            dest=target/rel
            dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists():shutil.copy2(path,dest)
            sha=digest(path)
            assert digest(dest)==sha,str(path)
            hashes.append({'path':str(rel),'sha256':sha})
        mapping.append({'source':str(source),'target':str(target),'files':len(hashes),'hashes':hashes})
        print(json.dumps({'copied':str(source),'verified_files':len(hashes)}),flush=True)
    (ROOT/'mapping.json').write_text(json.dumps(mapping,indent=2)+'\n')


if __name__=='__main__':main()
