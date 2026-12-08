"""Quantitative quality audit of original, CLAHE and histogram-equalized images."""
from pathlib import Path
import argparse, csv
import numpy as np
import matplotlib.pyplot as plt
from src.preprocessing_reproducibility import METHODS

def main():
 p=argparse.ArgumentParser(); p.add_argument('--raw',type=Path,default=Path('data/raw/pneumoniamnist.npz')); p.add_argument('--processed',type=Path,default=Path('data/processed')); p.add_argument('--out',type=Path,default=Path('outputs')); a=p.parse_args()
 a.processed.mkdir(parents=True,exist_ok=True); (a.out/'results/week3').mkdir(parents=True,exist_ok=True); (a.out/'figures/week3').mkdir(parents=True,exist_ok=True)
 rows=[]
 for method in METHODS:
  path=a.raw if method=='original' else a.processed/f'pneumoniamnist_{method}.npz'
  with np.load(path) as d:
   for split in ('train','val','test'):
    x=d[f'{split}_images']; y=d[f'{split}_labels'].reshape(-1)
    contrast=np.std(x.astype(np.float32),axis=(1,2))
    near=((x<=5)|(x>=250)).mean()*100
    rows.append({'split':split,'method':method,'images':len(x),'shape':str(tuple(x.shape[1:])),'dtype':str(x.dtype),'mean_image_contrast':float(contrast.mean()),'near_extreme_pixels_percent':float(near),'labels_unique':','.join(map(str,np.unique(y)))})
 with (a.out/'results/week3/preprocessing_quality.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
 # Figure uses same first validation example per class across transformations.
 with np.load(a.raw) as d: x0=d['val_images']; y=d['val_labels'].reshape(-1)
 indices=[int(np.flatnonzero(y==c)[0]) for c in (0,1)]
 fig,axs=plt.subplots(2,3,figsize=(10,6))
 for col,m in enumerate(METHODS):
  path=a.raw if m=='original' else a.processed/f'pneumoniamnist_{m}.npz'
  with np.load(path) as d:
   for row,idx in enumerate(indices): axs[row,col].imshow(d['val_images'][idx],cmap='gray',vmin=0,vmax=255); axs[row,col].set_title(f'{m} - {"Normal" if row==0 else "Pneumonia"}'); axs[row,col].axis('off')
 fig.suptitle('Same validation images across preprocessing methods'); fig.tight_layout(); fig.savefig(a.out/'figures/week3/preprocessing_quality_examples.png',dpi=200); plt.close(fig)
 print(f'Wrote {len(rows)} QA rows and comparison figure.')
if __name__=='__main__': main()
