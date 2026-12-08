from pathlib import Path
import numpy as np

def test_official_split_contract():
    path=Path('data/raw/pneumoniamnist.npz')
    if not path.exists():
        return
    with np.load(path) as d:
        expected={'train':(3882,388,3494),'val':(524,135,389),'test':(624,234,390)}
        for split,(n,n0,n1) in expected.items():
            x=d[f'{split}_images']; y=d[f'{split}_labels'].reshape(-1)
            assert x.shape==(n,28,28) and x.dtype==np.uint8
            assert len(y)==n and int((y==0).sum())==n0 and int((y==1).sum())==n1
