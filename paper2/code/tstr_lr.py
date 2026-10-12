"""Review response: train-on-synthetic, test-on-real mortality AUROC with a bag-of-codes
logistic regression, for every saved cell and seed (reference, calibrated, Bernoulli-only,
untruncated probes). Why: the paper's LSTM classifier, trained on 6,000 synthetic patients
with 1 to 10 percent positives, collapses to the majority class (balanced accuracy 0.50)
and its ranking is noise, so its AUROC is not an estimate of utility; the logistic
regression on the per-patient multi-hot bag is stable at this size. Writes
results/analysis/tstr_lr_auroc.csv. CPU only. Usage: python tstr_lr.py
"""
import sys, warnings, os, re, json; warnings.filterwarnings("ignore")
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import eval_lib as EL, pandas as pd, numpy as np
from response_common import DEFAULT_DATA
from disc_rerun import bag_matrix, binary_metrics
from sklearn.linear_model import LogisticRegression
R = str(__import__('pathlib').Path(__file__).parents[1] / 'results')
rows = []
for ds in ['mimic', 'mimic_iv', 'eicu']:
    real_df, _, _, multi_cols, seq_key, seq_idx = EL.load_dataset(ds, DEFAULT_DATA)
    code_col = multi_cols[0]; label_col = 'EXPIRE_FLAG'
    real_long = EL._explode_multicat_for_ehr(real_df, code_col, seq_key, seq_idx, label_col)
    real_long[label_col] = pd.to_numeric(real_long[label_col], errors='coerce').fillna(0).astype(int)
    tr_ids, te_ids = EL.ehr_patient_split(ds, real_df, seq_key, DEFAULT_DATA)
    tr_ids, te_ids = set(map(str, tr_ids)), set(map(str, te_ids))
    train_ehr = real_long[real_long[seq_key].isin(tr_ids)]; test_ehr = real_long[real_long[seq_key].isin(te_ids)]
    yte = test_ehr.groupby(seq_key)[label_col].max()
    def lr_tstr(train_long):
        codes = sorted(set(train_long[code_col]) | set(test_ehr[code_col])); c2i = {c: i for i, c in enumerate(codes)}
        ytr = train_long.groupby(seq_key)[label_col].max()
        if ytr.nunique() < 2: return float('nan')
        Xtr = bag_matrix(train_long, seq_key, code_col, c2i, ytr.index); Xte = bag_matrix(test_ehr, seq_key, code_col, c2i, yte.index)
        lr = LogisticRegression(max_iter=2000, C=1.0, solver='liblinear', random_state=0).fit(Xtr, ytr.values)
        return binary_metrics(yte.values, lr.predict_proba(Xte)[:, 1], 'lr')['lr_auroc']
    real_auroc = lr_tstr(train_ehr)
    rows.append(dict(dataset=ds, model='real', variant='train', seed=0, auroc=real_auroc))
    print(f"[{ds}] real-trained LR AUROC {real_auroc:.3f}", flush=True)
    for m in ['halo', 'gpt2', 'promptehr', 'corgan', 'medgan']:
        for v in ['vanilla', 'calib', 'vanilla_bern', 'calib_notrunc', 'vanilla_notrunc']:
            for s in [0, 1, 2]:
                p = f'{R}/{m}/{ds}/{v}__s{s}/synth.csv'
                if not os.path.exists(p): continue
                syn_df = pd.read_csv(p)
                syn = EL._explode_multicat_for_ehr(syn_df, code_col, seq_key, seq_idx, label_col)
                syn[label_col] = pd.to_numeric(syn[label_col], errors='coerce').fillna(0).astype(int)
                a = lr_tstr(syn)
                rows.append(dict(dataset=ds, model=m, variant=v, seed=s, auroc=a, syn_rate=float(syn.groupby(seq_key)[label_col].max().mean())))
                print(f"[{ds}] {m:10}{v:16}s{s} AUROC {a:.3f}", flush=True)
df = pd.DataFrame(rows); df.to_csv(f'{R}/analysis/tstr_lr_auroc.csv', index=False)
g = df[df.model != 'real'].groupby(['dataset', 'model', 'variant']).auroc.agg(['mean', 'std', 'size']).round(3)
print(g.to_string())
print("DONE")
