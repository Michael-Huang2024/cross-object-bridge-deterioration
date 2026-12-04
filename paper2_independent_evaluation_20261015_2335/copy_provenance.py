"""Small, read-only source snapshots for review; never execute copied loaders."""
from core import *
install_guard();verify_protocol();folder=O/'provenance';folder.mkdir(exist_ok=True);rows=[]
files=[F/k for k in ['adapter.py','legacy_data_snapshot.py','prepare.py','common.py','train.py','feature_schema.json','protocol.json']]+[OLD/'snapshots/source_simulator.py']+list(F.glob('statistics/normal??_r?.json'))
for p in files:
 target=folder/('original_'+p.name)
 if target.exists():assert sha(target)==sha(p)
 else:shutil.copyfile(p,target)
 rows.append(dict(original_path=str(p),snapshot_path=str(target.relative_to(O)),sha256=sha(p),exact_copy=sha(p)==sha(target)))
atomic_csv(O/'provenance_manifest.csv',rows)
(folder/'README_ZH.md').write_text('这些是关键原始源码、schema、训练协议和六套scaler的逐字节只读快照，仅供审查。它们没有在此目录运行。不要执行原prepare、train或legacy默认构造器；实际独立评价仅使用core.extract抽取simulate/features并按白名单读原adapter，数据来自新目录。原始文件保持不变。',encoding='utf8')
log('Read-only provenance snapshots saved; no new computation or scoring')
