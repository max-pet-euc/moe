from pathlib import Path
import argparse, re, html, subprocess, shutil, sys
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import statsmodels.api as sm

ROOT=Path(__file__).resolve().parent

def norm(x):
    return re.sub(r'[^a-z0-9]+','_',str(x).strip().lower()).strip('_')
def regions(x):
    return [norm(v) for v in str(x).split(';') if v.strip()]
def read(path):
    d=pd.read_csv(path, encoding='utf-8-sig'); d.columns=[norm(c) for c in d.columns]
    aliases={'date':'date_day','country':'country_code','geo_region':'region','region_name':'region','consult_paid':'cp','consults_paid':'cp','quiz_started':'qs','quiz_starts':'qs','orders_paid':'op','order_paid':'op'}
    d=d.rename(columns={k:v for k,v in aliases.items() if k in d and v not in d})
    if d.columns.duplicated().any(): raise ValueError(f'Duplicate columns: {path}')
    d['date_day']=pd.to_datetime(d.date_day,errors='raise').dt.normalize()
    for c in ['country_code','brand','problem_type','region','channel']:
        if c in d: d[c]=d[c].map(norm)
    if 'brand' in d: d['brand']=d.brand.replace({'her':'hers','jpr':'juniper','him':'hims'})
    return d

def scope(d,e):
    for c in ['country_code','brand','problem_type']:
        if c not in d: raise ValueError(f'Missing scope column {c}; available: {list(d)}')
        val=norm(e[c]); val={'her':'hers','jpr':'juniper','him':'hims'}.get(val,val) if c=='brand' else val
        d=d[d[c]==val]
    if d.empty: raise ValueError('No matching rows for experiment scope')
    return d

def design(w, cols):
    x=w[cols].copy(); x['trend']=np.arange(len(w))/7
    for i in range(1,7): x[f'dow_{i}']=(w.index.dayofweek==i).astype(float)
    return sm.add_constant(x,has_constant='add').astype(float)

def run_metric(d,e,metric,out,engine):
    start,end,ts,te,pe=[pd.Timestamp(e[k]) for k in ['pre_start','pre_end','test_start','test_end','post_test_end']]
    if not start<=end<ts<=te<=pe or ts-end!=pd.Timedelta(days=1): raise ValueError('Invalid or non-contiguous periods')
    if metric not in d: raise ValueError(f'Missing metric {metric}; columns: {list(d)}')
    d=d.copy(); d[metric]=pd.to_numeric(d[metric],errors='raise')
    if d.duplicated(['date_day','region']).any(): raise ValueError('Duplicate date/region rows after scope filter; aggregate upstream')
    w=d.pivot(index='date_day',columns='region',values=metric).reindex(pd.date_range(start,pe))
    treatment=regions(e['treatment_regions']); excluded=set(regions(e['excluded_regions']))|set(treatment)
    if not set(treatment)<=set(w): raise ValueError(f'Treatment missing; available regions: {list(w)}')
    y=w[treatment].sum(axis=1,min_count=len(treatment))
    if y.isna().any(): raise ValueError(f'Missing treatment observations: {list(y[y.isna()].index.date)}')
    pre=w.loc[start:end]; candidates=[c for c in w if c not in excluded] if e['control_regions']=='auto' else regions(e['control_regions'])
    candidates=[c for c in candidates if c not in excluded and c in w]
    n=len(pre); hold=max(7,n//4); train=n-hold
    if train<21: raise ValueError('Need at least 28 pre-period days')
    w['target']=y
    scores=[]
    for c in candidates:
        if w[c].isna().any() or pre[c].std()==0: continue
        x=design(w,[c]); fit=sm.OLS(y.iloc[:train],x.iloc[:train]).fit(); pred=fit.predict(x.iloc[train:n]); rmse=float(np.sqrt(np.mean((y.iloc[train:n]-pred)**2)))
        scores.append((c,rmse,float(pre[c].corr(y.loc[start:end]))))
    scores.sort(key=lambda t:t[1]); pd.DataFrame(scores,columns=['region','validation_rmse','pre_correlation']).to_csv(out/f'{metric}_controls.csv',index=False)
    if not scores: raise ValueError('No complete eligible controls')
    cols=[scores[0][0]]; x=design(w,cols); baseline=sm.OLS(y.iloc[:train],design(w,[]).iloc[:train]).fit(); bp=baseline.predict(design(w,[]).iloc[train:n]); br=float(np.sqrt(np.mean((y.iloc[train:n]-bp)**2)))
    notes=[f'Selected {cols[0]} using pre-period holdout RMSE {scores[0][1]:.2f}; calendar-only RMSE {br:.2f}.', 'Control selection is exploratory; intervals do not account for selection uncertainty.']
    if scores[0][1]>=br: notes.append('WARNING: selected control did not beat calendar-only validation.')
    if n<90: notes.append('WARNING: short training period (<90 days).')
    if (te-ts).days+1<14: notes.append('WARNING: short intervention (<14 days); delayed conversions may be missed.')
    alpha=1-float(e['confidence_level']); post=w.index>=ts
    if engine=='causalimpact':
        inp=w[['target']+cols].rename_axis('date_day'); inp.to_csv(out/f'{metric}_input.csv')
        subprocess.run(['Rscript',str(ROOT/'src/impact.R'),str(out/f'{metric}_input.csv'),str(start.date()),str(end.date()),str(ts.date()),str(pe.date()),str(1-alpha),str(out/f'{metric}_series.csv'),str(out/f'{metric}_summary.txt')],check=True)
        s=pd.read_csv(out/f'{metric}_series.csv',parse_dates=['date_day']).set_index('date_day').reindex(w.index)
        pred=s['point.pred']; lo=s['point.pred.lower']; hi=s['point.pred.upper']; final=s.loc[pe]; interval=(final['cum.effect.lower'],final['cum.effect.upper']); summary=(out/f'{metric}_summary.txt').read_text()
    else:
        fit=sm.OLS(y.iloc[:n],x.iloc[:n]).fit(); sf=fit.get_prediction(x).summary_frame(alpha=alpha); pred=sf['mean']; lo=sf['obs_ci_lower']; hi=sf['obs_ci_upper']; interval=(np.nan,np.nan); summary='OLS diagnostic only; not CausalImpact. No cumulative uncertainty or significance claim.'
    actual=float(y[post].sum()); expected=float(pred[post].sum()); inc=actual-expected; lift=100*inc/expected if expected>0 else np.nan
    if engine=='ols': pd.DataFrame({'actual':y,'predicted':pred,'lower':lo,'upper':hi,'effect':y-pred}).rename_axis('date_day').to_csv(out/f'{metric}_series.csv')
    fig,ax=plt.subplots(figsize=(10,4)); ax.plot(y.index,y,label='Actual'); ax.plot(pred.index,pred,label='Counterfactual'); ax.fill_between(w.index,lo.to_numpy(float),hi.to_numpy(float),alpha=.18); ax.axvline(ts,color='grey',linestyle='--'); ax.legend(); ax.set_title(metric.upper()); fig.tight_layout(); fig.savefig(out/f'{metric}.png',dpi=130); plt.close(fig)
    return dict(metric=metric,actual=actual,expected=expected,incremental=inc,lift_pct=lift,lower=interval[0],upper=interval[1],notes=' '.join(notes),summary=summary)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-dir',type=Path,default=ROOT.parent/'data/raw'); p.add_argument('--engine',choices=['causalimpact','ols'],default='causalimpact'); p.add_argument('--config',type=Path,default=ROOT/'config/config_experiments.csv'); a=p.parse_args()
    if a.engine=='causalimpact' and not shutil.which('Rscript'): sys.exit('Rscript missing. See README for setup, or run --engine ols for diagnostic only.')
    d=read(a.data_dir/'data_geo_targets.csv'); cfg=pd.read_csv(a.config,dtype=str).fillna(''); failures=0
    for _,e in cfg.iterrows():
        if e.enabled.lower()!='true': continue
        out=ROOT/'outputs'/f'{norm(e.experiment_id)}_{datetime.now():%Y%m%d_%H%M%S_%f}'; out.mkdir(parents=True); results=[]; errors=[]
        try:
            scoped=scope(d,e)
            for m in [e.primary_metric]+regions(e.secondary_metrics):
                try: results.append(run_metric(scoped,e,m,out,a.engine))
                except Exception as exc: errors.append(f'{m}: {exc}')
        except Exception as exc: errors.append(str(exc))
        media_note='Media and calendar files are not model inputs in V1; verify delivery and concurrent changes manually.'
        rows=pd.DataFrame(results); rows.to_csv(out/'summary.csv',index=False)
        esc=html.escape; parts=[f'<h1>{esc(e.experiment_name)}</h1><p>Engine: {a.engine} | {esc(e.test_start)} to {esc(e.post_test_end)} | Configured additional spend: {esc(e.currency)} {esc(e.additional_spend)}</p><p>{media_note}</p><p>Non-randomised analysis: causal interpretation requires unaffected controls and stable relationships. No placebo calibration yet.</p>']
        for r in results:
            parts.append(f'<h2>{r["metric"].upper()}</h2><p>Actual {r["actual"]:,.1f} | Expected {r["expected"]:,.1f} | Incremental {r["incremental"]:,.1f} | Lift {r["lift_pct"]:.1f}% | Cumulative interval [{r["lower"]:.1f}, {r["upper"]:.1f}]</p>')
            if r['incremental']>0 and e.additional_spend: parts.append(f'<p>Configured spend / incremental outcome: {esc(e.currency)} {float(e.additional_spend)/r["incremental"]:,.2f} (point estimate)</p>')
            parts.append(f'<p>{esc(r["notes"])}</p><img src="{r["metric"]}.png"><pre>{esc(r["summary"])}</pre>')
        parts.extend(f'<p style="color:#a00">{esc(x)}</p>' for x in errors); (out/'report.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font:16px system-ui;max-width:1000px;margin:40px auto;padding:20px}img{max-width:100%}pre{white-space:pre-wrap}</style>'+''.join(parts)); print(out/'report.html'); failures+=len(errors)
    return int(failures>0)
if __name__=='__main__': sys.exit(main())
