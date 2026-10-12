import numpy as np, pandas as pd, glob, re, math
rng=np.random.default_rng(0)
E='results/eval/paper1_iclr'
CORP=['synthea_covid_10k','eicu','mimic_iv','mimic']
fitted=pd.read_csv('paper1/images/fig2_law_table.csv'); fitted=fitted[fitted.source=='visit-length strata']
fk={(r.dataset,r.label.split(':')[1]):r.K95 for r in fitted.itertuples()}
# ---- per-band seed-mean curves
bands=[]
for ds in CORP:
    d=pd.read_csv(f'{E}/e13_mladder_{ds}.csv')
    for band,g in d.groupby('band',sort=False):
        m=float(g.m_band_mean.iloc[0])
        c=g.groupby('K').cooccur_pearson_phi.mean().sort_index()
        ks=c.index.values.astype(float); q=c.values
        R=(q-q[0])/(q[-1]-q[0])
        bands.append(dict(ds=ds,band=band,m=m,K=ks,R=R,Q1=q[0],Qf=q[-1],Kfit=fk[(ds,band)]))
def interp_k(ks,R,tau):
    """first crossing of tau, linear in log K"""
    for i in range(1,len(ks)):
        if R[i]>=tau:
            if R[i-1]>=tau: return ks[i-1]
            f=(tau-R[i-1])/(R[i]-R[i-1]); return math.exp(math.log(ks[i-1])+f*(math.log(ks[i])-math.log(ks[i-1])))
    return np.nan
for b in bands:
    for tau in (0.90,0.95,0.99): b[f'Ki{int(tau*100)}']=interp_k(b['K'],b['R'],tau)
df=pd.DataFrame([{k:v for k,v in b.items() if k not in('K','R')} for b in bands])
print("== per band: fitted K95 (paper) vs interpolated K95/K90/K99 (no curve fit) ==")
for r in df.itertuples(): print(f"  {r.ds:18s} {r.band:6s} m={r.m:5.1f}  Kfit={r.Kfit:5.2f}  Ki95={r.Ki95:5.2f}  Ki90={r.Ki90:5.2f}  Ki99={r.Ki99:5.2f}  Qfull={r.Qf:.3f}")
def powfit(m,k):
    ok=np.isfinite(k)&(k>0); X=np.c_[np.ones(ok.sum()),np.log(m[ok])]; c=np.linalg.lstsq(X,np.log(k[ok]),rcond=None)[0]
    res=np.log(k[ok])-X@c; return math.exp(c[0]),c[1],math.sqrt(np.mean(res**2)),ok.sum()
def boot(m,k,ds,n=2000):
    bs=[];cs=[]
    ok=np.isfinite(k); m,k,ds=m[ok],k[ok],ds[ok]; idx=np.arange(len(m)); corps=sorted(set(ds))
    for _ in range(n):
        i=rng.choice(idx,len(idx)); bs.append(powfit(m[i],k[i])[1])
        pick=rng.choice(corps,len(corps)); j=np.concatenate([idx[ds==c] for c in pick]); cs.append(powfit(m[j],k[j])[1])
    return np.percentile(bs,[2.5,97.5]),np.percentile(cs,[2.5,97.5])
print("\n== power-law fit of K_tau on m, 28 bands: fitted-budget route vs interpolated route ==")
for col,name in [('Kfit','paper (saturating fit then power law)'),('Ki95','interpolated K95'),('Ki90','interpolated K90'),('Ki99','interpolated K99')]:
    a,b,rm,n=powfit(df.m.values,df[col].values); bb,cb=boot(df.m.values,df[col].values,df.ds.values)
    print(f"  {name:42s} n={n:2d} a={a:.2f} b={b:.2f}  band CI [{bb[0]:.2f},{bb[1]:.2f}]  corpus CI [{cb[0]:.2f},{cb[1]:.2f}]  rmse_log={rm:.3f}  K(11.82)={a*11.82**b:.2f}")
# LOCO for interpolated K95
def loco(col):
    errs=[]
    for c in CORP:
        tr=df[df.ds!=c]; te=df[df.ds==c]; a,b,_,_=powfit(tr.m.values,tr[col].values)
        ok=np.isfinite(te[col].values); errs.append(math.sqrt(np.mean((np.log(a*te.m.values[ok]**b)-np.log(te[col].values[ok]))**2)))
    return math.sqrt(np.mean(np.square(errs))),errs
for col in ('Kfit','Ki95'): p,e=loco(col); print(f"  LOCO {col}: pooled {p:.3f}  per corpus {np.round(e,3)}")
# ---- joint surface: log U = log c + beta log m - alpha log K,  K>=2, K<=m, U>0.01
pts=[]
for b in bands:
    for k,R in zip(b['K'],b['R']):
        U=1-R
        if k>=2 and k<=b['m'] and U>0.01: pts.append((b['ds'],b['band'],b['m'],k,U))
P=pd.DataFrame(pts,columns=['ds','band','m','K','U'])
X=np.c_[np.ones(len(P)),np.log(P.m),np.log(P.K)]; y=np.log(P.U); c=np.linalg.lstsq(X,y,rcond=None)[0]; res=y-X@c
r2=1-np.sum(res**2)/np.sum((y-y.mean())**2)
logc,beta,malpha=c; alpha=-malpha
print(f"\n== ONE joint fit over all band points (n={len(P)}): 1-R = c * m^beta * K^-alpha ==")
print(f"  c={math.exp(logc):.3f} beta={beta:.3f} alpha={alpha:.3f}  -> budget exponent b=beta/alpha={beta/alpha:.3f}  R2(logU)={r2:.3f} rmse_logU={math.sqrt(np.mean(res**2)):.3f}")
for tau in (0.90,0.95,0.99):
    pref=(math.exp(logc)/(1-tau))**(1/alpha); print(f"  K_{int(tau*100)}(m) = {pref:.2f} * m^{beta/alpha:.2f}   at m=11.82: {pref*11.82**(beta/alpha):.2f}   at m=4.04: {pref*4.04**(beta/alpha):.2f}")
# bootstrap the joint fit by band and by corpus
def jfit(Pp):
    X=np.c_[np.ones(len(Pp)),np.log(Pp.m),np.log(Pp.K)]; cc=np.linalg.lstsq(X,np.log(Pp.U),rcond=None)[0]; return cc[1]/(-cc[2])
bl=list(P.groupby(['ds','band']).groups.keys()); bb=[];cb=[]
for _ in range(1000):
    pick=[bl[i] for i in rng.choice(len(bl),len(bl))]; bb.append(jfit(pd.concat([P[(P.ds==d)&(P.band==b)] for d,b in pick])))
    pc=rng.choice(CORP,4); cb.append(jfit(pd.concat([P[P.ds==d] for d in pc])))
print(f"  b bootstrap: bands [{np.percentile(bb,2.5):.2f},{np.percentile(bb,97.5):.2f}]  corpora [{np.percentile(cb,2.5):.2f},{np.percentile(cb,97.5):.2f}]")
# ---- interaction model: alpha depends on log m
X2=np.c_[np.ones(len(P)),np.log(P.m),np.log(P.K),np.log(P.m)*np.log(P.K)]; c2=np.linalg.lstsq(X2,y,rcond=None)[0]; res2=y-X2@c2
r22=1-np.sum(res2**2)/np.sum((y-y.mean())**2)
print(f"\n== joint fit with alpha(m) = a0 + a1 log m (n={len(P)}): R2={r22:.3f}, a0={-c2[2]:.3f}, a1={-c2[3]:.3f}, beta={c2[1]:.3f} ==")
def Ktau(m,tau): return math.exp((c2[0]+c2[1]*math.log(m)+math.log(1/(1-tau)))/(-(c2[2]+c2[3]*math.log(m))))
for tau in (0.90,0.95,0.99):
    ks=[Ktau(m,tau) for m in (2,4.04,11.82,30)]; le=(math.log(Ktau(30,tau))-math.log(Ktau(2,tau)))/math.log(15)
    print(f"  K_{int(tau*100)}: m=2:{ks[0]:.2f} 4.04:{ks[1]:.2f} 11.82:{ks[2]:.2f} 30:{ks[3]:.2f}  mean log-slope 2..30 = {le:.2f}")
# ---- per-band alpha (slope of log U on log K), trend with m
print("\n== per-band tail slope alpha (log U vs log K, K>=2) against m ==")
rows=[]
for (ds,band),g in P.groupby(['ds','band'],sort=False):
    if len(g)<3: continue
    cc=np.polyfit(np.log(g.K),np.log(g.U),1); rows.append((ds,band,g.m.iloc[0],-cc[0],math.exp(cc[1]),len(g)))
A=pd.DataFrame(rows,columns=['ds','band','m','alpha','U2ish','n'])
for r in A.itertuples(): print(f"  {r.ds:18s} {r.band:6s} m={r.m:5.1f} alpha={r.alpha:5.2f} n={r.n}")
cc=np.polyfit(np.log(A.m),np.log(A.alpha),1); print(f"  alpha ~ m^{cc[0]:.2f}   (Spearman alpha vs m: {A[['m','alpha']].corr('spearman').iloc[0,1]:.2f})")
P.to_csv(f'{__import__("os").environ["S"]}/joint_points.csv',index=False); df.to_csv(f'{__import__("os").environ["S"]}/band_budgets.csv',index=False)

# ---- appended 2026-09-20 late: the ladder as one curve (exponent against recovery target) ----
# Run standalone with the block above already executed (uses `bands`, `interp`, CORP, E, rng).
def _ladder():
    def fit(sel,tau):
        m=np.array([b['m'] for b in sel]); k=np.array([interp(b['K'],b['R'],tau) for b in sel]); ok=np.isfinite(k)
        X=np.c_[np.ones(ok.sum()),np.log(m[ok])]; c=np.linalg.lstsq(X,np.log(k[ok]),rcond=None)[0]; return c[1]
    for tau in (0.80,0.85,0.90,0.925,0.95,0.975,0.99):
        b=fit(bands,tau); bb=[fit([bands[j] for j in rng.choice(len(bands),len(bands))],tau) for _ in range(1000)]
        print(f"target {tau:.3f}  exponent {b:.2f}  bands CI [{np.percentile(bb,2.5):.2f},{np.percentile(bb,97.5):.2f}]")
if __name__=='__main__' and False:
    _ladder()
