"""Audit official PneumoniaMNIST split integrity and exact duplicate overlap."""
from pathlib import Path
import argparse, hashlib, json, csv
import numpy as np

def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',type=Path,default=Path('data/raw/pneumoniamnist.npz')); p.add_argument('--out',type=Path,default=Path('outputs/results/week4')); a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    groups={}; split_rows=[]
    with np.load(a.input) as d:
        for split in ('train','val','test'):
            x=d[f'{split}_images']; y=d[f'{split}_labels'].reshape(-1)
            assert len(x)==len(y); assert x.ndim==3 and x.shape[1:]==(28,28); assert x.dtype==np.uint8
            assert set(np.unique(y)).issubset({0,1}); assert np.isfinite(x).all()
            constant=sum(int(im.min())==int(im.max()) for im in x)
            zero=sum(not np.any(im) for im in x)
            counts=np.bincount(y.astype(int),minlength=2)
            split_rows.append({'split':split,'images':len(x),'height':28,'width':28,'dtype':str(x.dtype),'normal':int(counts[0]),'pneumonia':int(counts[1]),'constant_images':constant,'all_zero_images':zero})
            for i,im in enumerate(x):
                h=hashlib.sha256(im.tobytes()).hexdigest(); groups.setdefault(h,[]).append((split,i,int(y[i])))
    dup=[v for v in groups.values() if len(v)>1]
    cross=[v for v in dup if len({r[0] for r in v})>1]
    rows=[]
    for gid,g in enumerate(dup,1):
        for split,idx,label in g: rows.append({'duplicate_group':gid,'split':split,'image_index':idx,'label':label,'cross_split':len({r[0] for r in g})>1})
    with (a.out/'split_integrity.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=split_rows[0].keys()); w.writeheader(); w.writerows(split_rows)
    with (a.out/'exact_duplicate_groups.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['duplicate_group','split','image_index','label','cross_split']); w.writeheader(); w.writerows(rows)
    report={'split_integrity':split_rows,'duplicate_groups_total':len(dup),'duplicate_groups_within_split':len(dup)-len(cross),'duplicate_groups_across_splits':len(cross),'rows_in_cross_split_groups':sum(map(len,cross)),'cross_split_groups_train_validation':sum({'train','val'} <= {r[0] for r in g} for g in cross),'conflicting_label_groups':sum(len({r[2] for r in g})>1 for g in dup),'cross_split_duplicate_members':[[{'split':s,'index':i,'label':y} for s,i,y in g] for g in cross]}
    (a.out/'dataset_integrity_report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='cross_split_duplicate_members'},indent=2))
if __name__=='__main__': main()
