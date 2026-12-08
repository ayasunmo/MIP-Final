"""Week 6: evaluate saved SVM and CNN models; never fit or tune on test data.
Run from the svm repository: python src/week6_comparison.py --cnn-root ../mip-cnn-week6
Only load trusted team checkpoints. Outputs are separate from existing team results.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from skimage.feature import hog
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, average_precision_score, roc_curve,
    precision_recall_curve, ConfusionMatrixDisplay)

ROOT = Path(__file__).resolve().parents[1]
METHODS = ('original', 'clahe', 'hist_eq')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_split(root, split):
    x = np.load(root / 'data' / f'{split}_images.npy')
    y = np.load(root / 'data' / f'{split}_labels.npy').reshape(-1).astype(int)
    if x.ndim == 4 and x.shape[-1] == 1:
        x = x.squeeze(-1)
    if x.shape != (len(y), 28, 28) or x.dtype != np.uint8:
        raise ValueError(f'Unexpected {split} array shape/type: {x.shape}, {x.dtype}')
    if not np.isin(y, [0, 1]).all():
        raise ValueError('Unexpected labels')
    return x, y


def features(images, config):
    return np.stack([hog(img, orientations=config['orientations'],
        pixels_per_cell=(config['cell_size'],)*2,
        cells_per_block=tuple(config['cells_per_block']),
        block_norm=config['block_norm']) for img in images])


def svm_predict(model, x, config):
    f = features(x, config)
    expected = getattr(model, 'n_features_in_', config.get('feature_count', f.shape[1]))
    if f.shape[1] != expected or f.shape[1] != config.get('feature_count', f.shape[1]):
        raise ValueError(f'HOG feature mismatch: got {f.shape[1]}, expected {expected}')
    if not np.array_equal(model.classes_, [0, 1]):
        raise ValueError('SVM class order must be [0,1]')
    return model.predict(f), model.decision_function(f).reshape(-1)


def cnn_predict(model, x):
    with torch.inference_mode():
        tensor = torch.from_numpy(x).unsqueeze(1).float() / 255.0
        return np.concatenate([torch.softmax(model(batch), dim=1)[:, 1].numpy()
                               for batch in tensor.split(128)])


def metrics(y, pred, score):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(samples=len(y), accuracy=accuracy_score(y,pred),
        precision=precision_score(y,pred,zero_division=0), recall=recall_score(y,pred,zero_division=0),
        f1=f1_score(y,pred,zero_division=0), macro_f1=f1_score(y,pred,average='macro',zero_division=0),
        specificity=tn/(tn+fp), roc_auc=roc_auc_score(y,score), average_precision=average_precision_score(y,score),
        TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp))


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cnn-root', type=Path, required=True)
    args = parser.parse_args()
    cnn_root = args.cnn_root.resolve()
    # Import the actual CNN branch implementation; run as a script, not python -m.
    sys.path.insert(0, str(cnn_root))
    from src.cnn import PneumoniaCNN
    from src.preprocessing import preprocess
    import inspect
    if Path(inspect.getfile(PneumoniaCNN)).resolve() != cnn_root/'src/cnn.py':
        raise RuntimeError('Wrong CNN module imported')
    if sha(ROOT/'src/preprocessing.py') != sha(cnn_root/'src/preprocessing.py'):
        raise RuntimeError('Preprocessing implementations differ; review before comparing')
    raw = {}
    for split, counts in [('train',(3882,388,3494)), ('val',(524,135,389)), ('test',(624,234,390))]:
        for kind in ('images','labels'):
            rel = Path('data') / f'{split}_{kind}.npy'
            if sha(ROOT/rel) != sha(cnn_root/rel):
                raise RuntimeError(f'Dataset mismatch: {rel}')
        x,y = load_split(ROOT, split)
        if (len(y), int((y==0).sum()), int((y==1).sum())) != counts:
            raise RuntimeError(f'Unexpected counts for {split}')
        raw[split] = (x,y)
    train_keys = {im.tobytes() for im in raw['train'][0]}
    val_keys = {im.tobytes() for im in raw['val'][0]}
    keep = np.array([im.tobytes() not in train_keys for im in raw['val'][0]])
    excluded = np.flatnonzero(~keep)
    test_overlap = [i for i, im in enumerate(raw['test'][0]) if im.tobytes() in train_keys | val_keys]
    print('Excluded validation indices:', excluded.tolist(), flush=True)
    print('Exact test overlap:', test_overlap, flush=True)
    if excluded.tolist() != [61,105,172,236,244,253,302,473] or test_overlap:
        raise RuntimeError('Duplicate audit differs from team report; investigate first')
    config = dict(orientations=9, cell_size=4, cells_per_block=[2,2], block_norm='L2-Hys',feature_count=1296)
    opt = json.loads((ROOT/'outputs/results/svm_week4/best_config.json').read_text())
    old_opt = json.loads((ROOT/'outputs/results/svm_week5/evaluated_config.json').read_text())
    if opt != old_opt:
        raise RuntimeError('Week 4 and Week 5 configurations differ')
    svm_dir = ROOT/'outputs/results/svm_week3'
    cnn_dir = cnn_root/'outputs/results'
    models = [(f'SVM {m}', 'svm',m,svm_dir/f'svm_{m}.joblib',config,None,'week3_standard') for m in METHODS]
    models += [('CNN original','cnn','original',cnn_dir/'cnn_baseline.pt',None,.5,'saved_checkpoint'),
               ('CNN clahe','cnn','clahe',cnn_dir/'cnn_clahe.pt',None,.5,'regularized_checkpoint'),
               ('CNN hist_eq','cnn','hist_eq',cnn_dir/'cnn_hist_eq.pt',None,.5,'saved_checkpoint'),
               ('SVM optimized','svm',opt['preprocessing'],ROOT/'outputs/results/svm_week4/best_svm.joblib',opt,None,'week4_selected'),
               ('SVM CNN-branch baseline','svm','original',cnn_dir/'svm_baseline.joblib',config,None,'team_benchmark_baseline'),
               ('CNN clahe threshold 0.21','cnn','clahe',cnn_dir/'cnn_clahe.pt',None,.21,'previous_validation_threshold')]
    for _,_,_,path,_,_,_ in models:
        if not path.is_file(): raise FileNotFoundError(path)
    processed = {(split,m): np.stack([preprocess(im,method=m) for im in raw[split][0]])
                 for split in ('val','test') for m in METHODS}
    rows, predictions, curves = [], [], {}
    for name,family,method,path,cfg,threshold,stage in models:
        print('Evaluating:',name,flush=True)
        if family=='svm': model=joblib.load(path)
        else:
            model=PneumoniaCNN()
            model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            model.eval()
        for split in ('val','test'):
            x=processed[split,method]; y=raw[split][1]
            if family=='svm': pred,score=svm_predict(model,x,cfg)
            else:
                score=cnn_predict(model,x); pred=(score>=threshold).astype(int)
            subsets=[('validation',np.ones(len(y),dtype=bool)),('validation_no_train_duplicates',keep)] if split=='val' else [('test',np.ones(len(y),dtype=bool))]
            for subset,mask in subsets:
                row=dict(model=name,stage=stage,preprocessing=method,split=subset,threshold='' if threshold is None else threshold,**metrics(y[mask],pred[mask],score[mask]))
                rows.append(row); curves[name,subset]=(y[mask],score[mask])
                for i in np.flatnonzero(mask):
                    predictions.append(dict(model=name,split=subset,index=int(i),true_label=int(y[i]),prediction=int(pred[i]),score=float(score[i])))
                print(f"  {subset}: acc={row['accuracy']:.4f} F1={row['f1']:.4f} macro-F1={row['macro_f1']:.4f} CM={row['TN'],row['FP'],row['FN'],row['TP']}",flush=True)
    out=ROOT/'outputs/results/week6'; figs=ROOT/'outputs/figures/week6'
    out.mkdir(parents=True,exist_ok=True); figs.mkdir(parents=True,exist_ok=True)
    write_csv(out/'unified_metrics.csv',rows); write_csv(out/'predictions.csv',predictions)
    lookup={(r['model'],r['split']):r for r in rows}
    checks=[]
    expected={'SVM optimized':(129,105,1,389),'SVM CNN-branch baseline':(146,88,3,387),
              'CNN original':(163,71,7,383),'CNN clahe':(192,42,18,372),'CNN clahe threshold 0.21':(152,82,7,383)}
    def check(name,split,exp):
        r=lookup[name,split]; got=tuple(r[k] for k in ('TN','FP','FN','TP'))
        checks.append(dict(model=name,split=split,expected=list(exp),actual=list(got),matches=got==exp))
        print('REPRODUCTION',name,split,'OK' if got==exp else f'MISMATCH: expected {exp}, got {got}')
    for name,exp in expected.items(): check(name,'test',exp)
    for m,exp in zip(METHODS,[(107,28,14,375),(100,35,21,368),(107,28,16,373)]): check('SVM '+m,'validation',exp)
    check('CNN clahe','validation',(133,2,32,357))
    (out/'audit.json').write_text(json.dumps(dict(excluded_validation_indices=excluded.tolist(),test_overlap_indices=test_overlap,
        model_sha256={name:sha(path) for name,_,_,path,_,_,_ in models}, reproduction_checks=checks,
        caveats=['No fitting or test-based tuning performed.','All saved models evaluated on test for descriptive comparison; test is not a fresh holdout for all models.',
                 'Saved CLAHE CNN includes extra regularization; checkpoint comparison is not a controlled preprocessing ablation.',
                 'Duplicate-filtered validation is a sensitivity analysis, not an independent model-selection set.']),indent=2))
    six=[m[0] for m in models[:6]]; all_names=[m[0] for m in models]
    def bars(names,splits,metric,filename,title):
        fig,ax=plt.subplots(figsize=(12,5)); x=np.arange(len(names)); width=.8/len(splits)
        for i,split in enumerate(splits):
            ax.bar(x+(i-(len(splits)-1)/2)*width,[lookup[n,split][metric] for n in names],width,label=split.replace('_',' '))
        ax.set_xticks(x); ax.set_xticklabels(names,rotation=25,ha='right'); ax.set_ylim(0,1.05); ax.set_ylabel(metric); ax.set_title(title); ax.legend(); fig.tight_layout(); fig.savefig(figs/filename,dpi=180); plt.close(fig)
    bars(six,['validation','validation_no_train_duplicates'],'macro_f1','duplicate_sensitivity.png','Validation sensitivity to exact train duplicates')
    bars(six,['validation','test'],'macro_f1','six_model_comparison.png','Saved models: validation and descriptive test comparison')
    for metric in ['accuracy','f1','recall','specificity']:
        bars(all_names,['test'],metric,f'test_{metric}.png',f'Test {metric} (fixed models and thresholds)')
    # Do not draw duplicate ROC/PR curves for the same CNN scores at different thresholds.
    curve_names=[n for n in all_names if n!='CNN clahe threshold 0.21']
    for kind in ('roc','pr'):
        fig,ax=plt.subplots(figsize=(8,6))
        for name in curve_names:
            y,s=curves[name,'test']; r=lookup[name,'test']
            if kind=='roc': a,b,_=roc_curve(y,s); label=f"{name} ({r['roc_auc']:.3f})"
            else: b,a,_=precision_recall_curve(y,s); label=f"{name} ({r['average_precision']:.3f})"
            ax.plot(a,b,label=label)
        ax.set_xlabel('False positive rate' if kind=='roc' else 'Recall'); ax.set_ylabel('True positive rate' if kind=='roc' else 'Precision'); ax.set_title('Test ROC' if kind=='roc' else 'Test precision-recall'); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(figs/f'test_{kind}.png',dpi=180); plt.close(fig)
    fig,axes=plt.subplots(3,3,figsize=(12,11))
    for name,ax in zip(all_names,axes.flat):
        r=lookup[name,'test']; ConfusionMatrixDisplay(np.array([[r['TN'],r['FP']],[r['FN'],r['TP']]]),display_labels=['Normal','Pneumonia']).plot(ax=ax,colorbar=False); ax.set_title(name,fontsize=10)
    fig.tight_layout(); fig.savefig(figs/'test_confusion_matrices.png',dpi=180); plt.close(fig)
    print('Saved:',out,figs,flush=True)
    if not all(c['matches'] for c in checks):
        print('WARNING: reproduction mismatches detected. Inspect audit.json before using results.',flush=True)

if __name__=='__main__':
    main()
