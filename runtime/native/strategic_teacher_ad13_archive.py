"""交付证据归档与逐成员SHA256读回；不复制完整原生/全量对话。"""

from release_config import path as release_path
import hashlib
import io
import json
import tarfile
from pathlib import Path

from strategic_teacher_check import DATA, ROOT, write
from strategic_teacher_finalize import OUT


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    quality=json.loads((OUT/'public-quality-final.json').read_text())
    assert quality['complete'] and not quality['privacy_errors']
    paths={}
    worktrees=release_path('STRATEGIC_TEACHER_AD13_ARCHIVE_LOCAL_STS2_WT', 'local/sts2_wt')
    for line in (ROOT/'ad13-source-files.txt').read_text().splitlines():
        path=Path(line)
        paths['code/'+str(path.relative_to(worktrees))]=path
    for path in (OUT/'viewer').glob('*.json'):paths['viewer/'+path.name]=path
    for name in ['README.md','manifest.json','jobs.json','training-rooms.jsonl']:
        paths['data/'+name]=DATA/name
    for folder in ['ad12','ad13']:
        for path in (DATA/'reports'/folder).glob('*'):
            if path.is_file():paths['reports/'+folder+'/'+path.name]=path
    for name in ['README.md','delivery-audit.json','public-quality-final.json']:
        paths['evidence/'+name]=OUT/name
    for name in ['names.json','references.json','native-attributes.json','tokens.json']:
        paths['checks/'+name]=ROOT/'checks/ad12'/name
    for name in ['ad13-regression-final.log','ad13-finalizer-types-final.log','ad13-public-quality-types.log','ad13-room-thread-types.log']:
        paths['quality/'+name]=Path('local/local-'+name)
    for name in ['STRATEGIC_PAGES.md','out/strategic-pages/revision8/CONTINUATION.md']:
        paths['docs/'+Path(name).name]=worktrees/'alphadefect'/name
    paths['docs/局外工具清单.md']=worktrees/'native-strategy/log/局外工具清单.md'
    target=OUT/'ad13-delivery-evidence.tar.gz'
    temp=target.with_suffix('.tmp')
    hashes={}
    with tarfile.open(temp,'w:gz',compresslevel=3) as archive:
        for name,path in sorted(paths.items()):
            assert path.is_file(),path
            data=path.read_bytes();hashes[name]=digest(data)
            info=tarfile.TarInfo(name);info.size=len(data);info.mode=0o644
            archive.addfile(info,io.BytesIO(data))
        data=json.dumps(hashes,ensure_ascii=False,sort_keys=True).encode()
        info=tarfile.TarInfo('SHA256-MANIFEST.json');info.size=len(data);info.mode=0o644
        archive.addfile(info,io.BytesIO(data))
    observed={}
    with tarfile.open(temp,'r|gz') as archive:
        for member in archive:
            assert member.isfile() and '..' not in Path(member.name).parts
            stream=archive.extractfile(member);assert stream is not None
            data=stream.read()
            if member.name=='SHA256-MANIFEST.json':assert json.loads(data)==hashes
            else:observed[member.name]=digest(data)
    assert observed==hashes
    temp.replace(target)
    sha=digest(target.read_bytes())
    target.with_suffix(target.suffix+'.sha256').write_text(sha+'  '+target.name+'\n')
    write(OUT/'archive-readback-final.json',{'archive':str(target),'sha256':sha,'members_verified':len(hashes),'all_members_sha256_match':True,'readback_complete':True,'scope':'五完整局+samples、房间训练索引、报告/全量检查证据、质量日志、代码和文档；完整8250局原生与对话原位保留DATA，不在此包重复复制；最终training_ready以归档外完成回执为准','complete':True})
    print(json.dumps({'archive':str(target),'sha256':sha,'members_verified':len(hashes),'complete':True}),flush=True)


if __name__=='__main__':
    main()
