from pathlib import Path
import argparse, re, html, base64, sys
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
ROOT=Path(__file__).resolve().parent

def norm(v):
    return re.sub(r'[^a-z0-9]+','_',str(v).strip().lower()).strip('_')
ALIASES={'country_code':{'uk':'gb'},'brand':{'her':'hers','jpr':'juniper','him':'hims'},'problem_type':{'weight_loss':'wl','hair_loss':'hl'},'region':{'greater_london':'london','south_east_england':'south_east','east_england':'east_of_england','east_of_england':'east_of_england','north_west':'north_west_england','south_west_england':'south_west','north_east_england':'north_east','yorkshire_and_the_humber':'yorkshire_and_humber'}}
def canonical(v,c):
    v=norm(v); return ALIASES.get(c,{}).get(v,v)
def split(v,c=''): return [canonical(x,c) for x in str(v).split(';') if x.strip()]
def read(path):
    d=pd.read_csv(path,encoding='utf-8-sig'); d.columns=[norm(c) for c in d]
    aliases={'date':'date_day','country':'country_code','geo_region':'region','region_name':'region','consult_paid':'cp','consults_paid':'cp','quiz_started':'qs','quiz_starts':'qs','orders_paid':'op','order_paid':'op'}
    d=d.rename(columns={k:v for k,v in aliases.items() if k in d and v not in d})
    if d.columns.duplicated().any(): raise ValueError('Duplicate columns')
    d['date_day']=pd.to_datetime(d.date_day,errors='raise').dt.normalize()
    for c in ALIASES:
        if c in d: d[c]=d[c].map(lambda v:canonical(v,c))
    return d

def scope(d,e):
    for c in ['country_code','brand','problem_type']:
        if c not in d: raise ValueError(f'Missing {c}; columns: {list(d)}')
    requested={c:canonical(e[c],c) for c in ['country_code','brand','problem_type']}
    mask=np.ones(len(d),dtype=bool)
    for c,v in requested.items(): mask &= d[c].eq(v).to_numpy()
    if not mask.any(): raise ValueError(f'No matching scope {requested}; available: {d[list(requested)].drop_duplicates().to_dict("records")}')
    return d.loc[mask].copy()

def market_key(value):
    parts=norm(value).split('_',1)
    if len(parts)!=2 or not all(parts): raise ValueError(f'Invalid market key: {value}; use gb_hers format')
    return canonical(parts[0],'country_code')+'_'+canonical(parts[1],'brand')

def prepare_market(d,e):
    required=['country_code','brand','problem_type','date_day']
    if not set(required)<=set(d): raise ValueError(f'Market targets require {required}')
    d=d.loc[d.problem_type.eq(canonical(e.problem_type,'problem_type'))].copy()
    invalid={'','nan','none','null','unknown','unassigned','not_set','na','n_a','undefined','missing'}
    d=d.loc[~d.country_code.isin(invalid)&~d.brand.isin(invalid)].copy()
    if d.duplicated(required).any(): raise ValueError('Market targets must have one row per date/country/brand/problem_type')
    d['region']=d.country_code+'_'+d.brand
    e=e.copy()
    e['treatment_regions']=market_key(e.country_code+'_'+e.brand)
    e['control_regions']='auto' if norm(e.get('control_markets','') or 'auto')=='auto' else ';'.join(market_key(v) for v in e.control_markets.split(';') if v.strip())
    e['excluded_regions']=';'.join(market_key(v) for v in e.get('excluded_markets','').split(';') if v.strip())
    return d,e

def design(w,cols,calendar):
    x=w[cols].copy(); x['trend']=np.arange(len(w))/7
    for i in range(7): x[f'dow_{i}']=(w.index.dayofweek==i).astype(float)
    for c in calendar:
        x['calendar_'+c]=calendar[c].reindex(w.index)
    return x.astype(float)
ALPHAS=[.01,.1,1,10,100,1000]
def fit(x,y,a): return make_pipeline(StandardScaler(),Ridge(alpha=a)).fit(x,y)
def tune(x,y,h=7):
    n=len(y); starts=list(range(n-h,20,-h))[::-1][-8:]
    if not starts: raise ValueError('Need at least 28 training days')
    scores=[]
    for a in ALPHAS:
        err=np.concatenate([y.iloc[s:s+h].to_numpy()-fit(x.iloc[:s],y.iloc[:s],a).predict(x.iloc[s:s+h]) for s in starts]); scores.append((a,float(np.sqrt(np.mean(err**2)))))
    return min(scores,key=lambda z:z[1]),scores

def calendar_data(path,index):
    notes=[]; out=pd.DataFrame(index=index)
    if not path.exists(): return out,['Calendar file absent; using derived weekday and trend.']
    try:
        d=read(path).set_index('date_day')
        if d.index.has_duplicates: raise ValueError('duplicate calendar dates')
        for c in ['bank_holiday','is_bank_holiday','public_holiday','is_public_holiday','payday','is_payday','christmas_period']:
            if c not in d: continue
            v=pd.to_numeric(d[c].replace({'true':1,'false':0,'TRUE':1,'FALSE':0}),errors='coerce').reindex(index)
            if v.notna().all(): out[c]=v
        notes.append('Calendar features used: '+(', '.join(out.columns) or 'none recognised; derived weekday and trend only'))
    except Exception as exc: notes.append(f'Calendar skipped: {exc}')
    return out,notes

def metric(d,e,m,out,data_dir):
    start,end,ts,te,pe=[pd.Timestamp(e[k]) for k in ['pre_start','pre_end','test_start','test_end','post_test_end']]
    if not start<=end<ts<=te<=pe or (ts-end).days!=1: raise ValueError('Invalid dates or gap before test')
    n=(end-start).days+1; h=(pe-ts).days+1; test_h=(te-ts).days+1
    if n<28: raise ValueError('Need at least 28 pre-period days')
    if m not in d: raise ValueError(f'Missing metric {m}')
    # Remove unknown geography before pivoting or selecting controls.
    invalid_regions = {'', 'nan', 'none', 'null', 'unknown', 'unassigned',
                       'undefined', 'not_set', 'n_a', 'na', 'missing'}
    valid_region = d['region'].notna() & ~d['region'].map(norm).isin(invalid_regions)
    removed = int((~valid_region).sum())
    d = d.loc[valid_region].copy()
    if d.empty: raise ValueError('No valid geographical regions after filtering')
    d[m]=pd.to_numeric(d[m].astype(str).str.replace(',','',regex=False),errors='raise')
    if d.duplicated(['date_day','region']).any(): raise ValueError('Duplicate date/region rows after scope filter')
    # Include earlier history for rolling placebo tests, but never in final fit.
    idx=pd.date_range(min(start,d.date_day.min()),pe); w=d.pivot(index='date_day',columns='region',values=m).reindex(idx)
    tr=split(e.treatment_regions,'region'); ex=set(split(e.excluded_regions,'region'))|set(tr)
    if not tr or not set(tr)<=set(w): raise ValueError(f'Treatment missing; available: {list(w)}')
    y=w[tr].sum(axis=1,min_count=len(tr)); active=w.loc[start:pe]; pre=active.loc[:end]; yp=y.loc[start:end]
    if y.loc[start:pe].isna().any(): raise ValueError('Missing treatment dates: '+str(y.loc[start:pe][y.loc[start:pe].isna()].index.date.tolist()))
    requested=list(w) if norm(e.control_regions)=='auto' else split(e.control_regions,'region')
    missing=set(requested)-set(w)
    if missing: raise ValueError(f'Explicit controls missing: {missing}')
    notes=[f'Excluded {removed} rows with invalid or unknown geography before modelling.']; unknown=ex-set(w)-set(tr)
    if unknown: notes.append(f'Excluded region names not found: {sorted(unknown)}; verify geography.')
    cols=[]; diagnostics=[]
    for c in w:
        reason='eligible'
        if c in ex: reason='treatment/excluded'
        elif c not in requested: reason='not requested'
        elif active[c].isna().any(): reason='missing observations'
        elif pre[c].std()==0: reason='constant pre-period'
        if reason=='eligible': cols.append(c)
        diagnostics.append({('market' if norm(e.get('test_type',''))=='market' else 'region'):c,'status':reason,'pre_total':pre[c].sum(min_count=1),'pre_correlation':pre[c].corr(yp)})
    pd.DataFrame(diagnostics).to_csv(out/f'{m}_controls.csv',index=False)
    if not cols: raise ValueError('No complete eligible controls')
    pre.assign(treatment_total=yp).corr().to_csv(out/f'{m}_correlations.csv')
    cal,cn=calendar_data(data_dir/'data_dates.csv',idx); notes+=cn
    x=design(w,cols,cal); xp=x.loc[start:end]; (alpha,cv),scores=tune(xp,yp); (_,baseline),_=tune(design(w,[],cal).loc[start:end],yp)
    pd.DataFrame(scores,columns=['alpha','cv_rmse']).to_csv(out/f'{m}_alpha.csv',index=False)
    model=fit(xp,yp,alpha); xx=x.loc[start:pe]; actual=y.loc[start:pe]; pred=pd.Series(model.predict(xx),index=xx.index); effect=actual-pred
    coef=model.named_steps['ridge'].coef_; pd.DataFrame({'feature':xx.columns,'standardised_coefficient':coef,'raw_coefficient':coef/model.named_steps['standardscaler'].scale_}).to_csv(out/f'{m}_coefficients.csv',index=False)
    # Historical non-overlapping pseudo-tests, same training length and horizon, nested tuning.
    place=[]
    for j in range(1,101):
        p_end=end-pd.Timedelta(days=(j-1)*h); p_start=p_end-pd.Timedelta(days=h-1); train_start=p_start-pd.Timedelta(days=n)
        if train_start<idx.min(): break
        px=x.loc[train_start:p_end]; py=y.loc[train_start:p_end]
        if px.isna().any().any() or py.isna().any(): continue
        (pa,_),_=tune(px.iloc[:n],py.iloc[:n]); pp=fit(px.iloc[:n],py.iloc[:n],pa).predict(px.iloc[n:]); err=float((py.iloc[n:].to_numpy()-pp).sum()); place.append({'start':p_start.date(),'end':p_end.date(),'error':err,'alpha':pa})
    pd.DataFrame(place,columns=['start','end','error','alpha']).to_csv(out/f'{m}_placebos.csv',index=False)
    post=effect.loc[ts:pe]; inc=float(post.sum()); expected=float(pred.loc[ts:pe].sum()); act=float(actual.loc[ts:pe].sum()); lift=100*inc/expected if expected>0 else np.nan
    level=float(e.confidence_level); tail=(1-level)/2; minimum=max(20,int(np.ceil(1/tail))) if 0<level<1 else 100000
    lo=hi=np.nan
    if len(place)>=minimum:
        q=np.quantile([p['error'] for p in place],[tail,1-tail]); lo,hi=inc-q[1],inc-q[0]
        notes.append('Empirical placebo error interval; assumes comparable historical forecast errors and no interventions in placebo windows. Not a causal confidence interval.')
    else: notes.append(f'Interval withheld: {len(place)} complete placebo windows; need {minimum} for requested empirical interval.')
    if n<90: notes.append('Short training period (<90 days).')
    if test_h<14: notes.append('Short campaign (<14 days); delayed outcomes may be missed.')
    if cv>=baseline: notes.append('Ridge controls did not improve on calendar-only CV.')
    if (pred.loc[ts:pe]<0).any(): notes.append('Negative daily forecasts: inspect model suitability; no clipping applied.')
    series=pd.DataFrame({'actual':actual,'predicted':pred,'effect':effect,'cumulative_post_effect':post.cumsum()}); series.to_csv(out/f'{m}_series.csv',index_label='date_day')
    fig,axs=plt.subplots(2,1,figsize=(10,6)); axs[0].plot(actual,label='Actual'); axs[0].plot(pred,label='Ridge (pre fitted / post predicted)'); axs[0].axvline(ts,color='grey',ls='--'); axs[0].legend(); axs[0].set_title(m.upper()); axs[1].plot(post.cumsum()); axs[1].axhline(0,color='grey',ls='--'); axs[1].set_title('Cumulative post-period effect'); fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(out/f'{m}.png',dpi=130); plt.close(fig)
    return dict(metric=m,actual=act,expected=expected,incremental=inc,lift_pct=lift,lower=lo,upper=hi,alpha=alpha,cv_rmse=cv,calendar_rmse=baseline,controls=';'.join(cols),placebo_count=len(place),campaign_incremental=float(effect.loc[ts:te].sum()),notes=' '.join(notes))

def media_note(path,e,out):
    try:
        d=scope(read(path),e); d['channel']=d.channel.map(norm); d['spend']=pd.to_numeric(d.spend,errors='raise'); d=d[d.channel==norm(e.channel)]; d=d[d.region.isin(split(e.treatment_regions,'region'))]; d=d[d.date_day.between(e.test_start,e.test_end)]; d.groupby('date_day').spend.sum().to_csv(out/'media_delivery.csv'); return f'Reported treatment-channel spend during campaign: {d.spend.sum():,.2f} ({len(d)} rows). Not necessarily incremental spend; verify coverage and currency.' if len(d) else 'No matching media delivery rows.'
    except Exception as exc: return f'Media diagnostic unavailable: {exc}'

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-dir',type=Path,default=ROOT.parent/'data/raw'); p.add_argument('--config',type=Path,default=ROOT/'config/config_experiments.csv'); p.add_argument('--engine',choices=['ridge'],default='ridge'); a=p.parse_args(); cfg=pd.read_csv(a.config,dtype=str).fillna(''); failures=0
    for _,e in cfg.iterrows():
        if e.enabled.lower()!='true': continue
        out=ROOT/'outputs'/f'{norm(e.experiment_id)}_{datetime.now():%Y%m%d_%H%M%S_%f}'; out.mkdir(parents=True); results=[]; errors=[]; pd.DataFrame([e]).to_csv(out/'experiment_config.csv',index=False)
        try:
            kind=norm(e.get('test_type','') or 'geo')
            if kind=='geo': scoped=scope(read(a.data_dir/'data_geo_targets.csv'),e); model_e=e
            elif kind=='market': scoped,model_e=prepare_market(read(a.data_dir/'data_market_targets.csv'),e)
            else: raise ValueError(f'Unsupported test_type: {kind}')
            for m in dict.fromkeys([norm(e.primary_metric)]+split(e.secondary_metrics)):
                try: results.append(metric(scoped,model_e,m,out,a.data_dir))
                except Exception as exc: errors.append(f'{m}: {exc}')
        except Exception as exc: errors.append(str(exc))
        pd.DataFrame(results).to_csv(out/'summary.csv',index=False); esc=html.escape
        # Keep full diagnostics in CSV; publish only the selected report sections.
        if norm(e.get("test_type", "") or "geo")=="geo": media_note(a.data_dir/"data_geo_media.csv",e,out)
        parts=[f'<h1>{esc(e.experiment_name)}</h1><p>Ridge | {esc(e.test_start)} to {esc(e.post_test_end)} | Configured incremental spend {esc(e.currency)} {esc(e.additional_spend)}</p>']
        for r in results:
            m=r['metric']
            if m == 'op': continue
            parts.append(f'<h2>{m.upper()}</h2><p>Actual {r["actual"]:,.1f} | Expected {r["expected"]:,.1f} | Incremental {r["incremental"]:,.1f} | Lift {r["lift_pct"]:.1f}%</p>')
            parts.append(f'<p>Alpha {r["alpha"]} | CV RMSE {r["cv_rmse"]:.2f} | Calendar-only {r["calendar_rmse"]:.2f} | Placebos {r["placebo_count"]}</p><p>Controls: {esc(r["controls"])}</p>')
            parts.append('<img src="data:image/png;base64,'+base64.b64encode((out/f'{m}.png').read_bytes()).decode()+'">')
            for suffix in ['controls','coefficients','alpha','placebos','correlations']:
                parts.append(f'<details><summary>{suffix.title()}</summary>'+pd.read_csv(out/f'{m}_{suffix}.csv').to_html(index=False,escape=True,float_format=lambda v:f'{v:.3f}')+'</details>')
        parts.extend(f'<p style="color:#a00">{esc(x)}</p>' for x in errors); (out/'report.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font:16px system-ui;max-width:1100px;margin:40px auto;padding:20px}img{max-width:100%}table{border-collapse:collapse;font-size:13px}td,th{padding:6px;border:1px solid #ddd}details{overflow:auto;margin:12px 0}</style>'+''.join(parts)); print(out/'report.html'); failures+=len(errors)
    return int(failures>0)
if __name__=='__main__': sys.exit(main())