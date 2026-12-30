"""Descriptive discount analysis; never feeds back into allocation."""
import html
import numpy as np
import pandas as pd
from .load_data import KEYS, MARKET


def table(headers, rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def fmt(x, digits=2):
    return f'{x:,.{digits}f}' if pd.notna(x) and np.isfinite(x) else '—'


def chart(frame, x, y, title, xlabel, ylabel, line=False):
    d=frame[[x,y]].replace([np.inf,-np.inf],np.nan).dropna()
    if d.empty: return ''
    xx=d[x].to_numpy(float); yy=d[y].to_numpy(float)
    lo,hi=xx.min(),xx.max(); a,b=yy.min(),yy.max()
    px=60+500*(xx-lo)/(hi-lo or 1); py=185-150*(yy-a)/(b-a or 1)
    marks=''.join(f'<circle cx="{u:.2f}" cy="{v:.2f}" r="2.5" fill="#5086bb" opacity=".55"/>' for u,v in zip(px,py))
    if line: marks='<polyline points="'+' '.join(f'{u:.2f},{v:.2f}' for u,v in zip(px,py))+'" fill="none" stroke="#5086bb" stroke-width="1.5"/>'+marks
    def xt(v): return str(pd.Timestamp.fromordinal(int(v)).date()) if line else fmt(v,1)
    return f'<figure style="margin:12px 0;min-width:0"><h3>{title}</h3><svg viewBox="0 0 590 235" style="width:100%;max-width:650px" role="img" aria-label="{title}"><path d="M60 25V185H560" fill="none" stroke="#8895a5"/>{marks}<g font-size="11" fill="#526073"><text x="55" y="35" text-anchor="end">{fmt(b,1)}</text><text x="55" y="185" text-anchor="end">{fmt(a,1)}</text><text x="60" y="202">{xt(lo)}</text><text x="560" y="202" text-anchor="end">{xt(hi)}</text><text x="310" y="225" text-anchor="middle">{xlabel}</text><text transform="translate(12 105) rotate(-90)" text-anchor="middle">{ylabel}</text></g></svg></figure>'


def discount_report(features, channels, coverage, allocation, out):
    spend=channels.groupby(KEYS,as_index=False)['spend'].sum(min_count=1)
    d=features.merge(spend,on=KEYS,how='left',validate='one_to_one')
    d['discount_pp']=100*d['discount_pct']
    for name,num,den in [('qs_to_cp','actual_cp_projection','actual_qs'),('qs_to_op','actual_op_projection','actual_qs'),('cpqs','spend','actual_qs'),('cac','spend','actual_op_projection')]:
        d[name]=d[num]/d[den].where(d[den]>0)
    d['week']=d.date_day.dt.normalize()-pd.to_timedelta(d.date_day.dt.dayofweek,unit='D')
    summary=[]; relationships=[]; weeks=[]; sections=[]
    metrics=[('QS','actual_qs'),('CP (uncohorted)','actual_cp'),('OP (uncohorted)','actual_op'),('Projected QS → CP','qs_to_cp'),('Projected QS → OP','qs_to_op'),('Blended CPQS','cpqs'),('Projected blended CAC','cac')]
    for market,g in d.groupby(MARKET):
        c=coverage.loc[(coverage.country_code==market[0])&(coverage.brand==market[1])].iloc[0]
        label=f'{market[0].upper()} · {market[1]}'
        w=g.groupby('week',as_index=False).agg(discount=('discount_pp','mean'),qs=('actual_qs','sum'),days=('date_day','size'),observed=('discount_pp','count'))
        w['ordinal']=w.week.map(lambda x:x.toordinal()); latest=w.iloc[-1]; prev=w.iloc[-2] if len(w)>1 else None
        previous=prev.discount if prev is not None else np.nan
        coef=c.get('discount_coefficient',np.nan)
        aa=allocation.loc[(allocation.country_code==market[0])&(allocation.brand==market[1])].drop_duplicates(KEYS) if not allocation.empty else pd.DataFrame()
        latest_a=aa.loc[aa.date_day>=latest.week] if not aa.empty else aa
        raw=latest_a['raw_discount_signal'].sum() if not latest_a.empty else np.nan
        final=latest_a['discount_qs'].sum() if not latest_a.empty else np.nan
        summary.append([label,fmt(c.coverage_pct,1)+'%',int(c.discount_days),fmt(100*c.discount_reference),str(latest.week.date()),fmt(latest.discount),fmt(previous),fmt(latest.discount-previous),f'{int(latest.observed)}/{int(latest.days)}','Yes' if c.discount_used else 'No',fmt(coef*.01,4),fmt(raw),fmt(final)])
        for _,r in w.iterrows(): weeks.append(dict(zip(MARKET,market),week=r.week,discount_pct=r.discount/100,actual_qs=r.qs,days=r.days,discount_days=r.observed))
        rows=[]
        for name,col in metrics:
            pair=g[['discount_pp',col]].replace([np.inf,-np.inf],np.nan).dropna(); n=len(pair)
            valid=n>=3 and pair.iloc[:,0].nunique()>1 and pair.iloc[:,1].nunique()>1
            p=pair.iloc[:,0].corr(pair.iloc[:,1]) if valid else np.nan
            s=pair.iloc[:,0].rank().corr(pair.iloc[:,1].rank()) if valid else np.nan
            relationships.append(dict(zip(MARKET,market),metric=name,n=n,pearson=p,spearman=s))
            rows.append([name,n,fmt(p,3),fmt(s,3)])
        charts=chart(w,'ordinal','discount','Weekly average discount','Week commencing','Discount (%)',True)+chart(w,'ordinal','qs','Weekly QS (partial weeks included)','Week commencing','QS',True)
        for title,col,ylabel in [('Discount vs daily QS','actual_qs','QS'),('Discount vs projected QS → OP','qs_to_op','Conversion fraction'),('Discount vs projected blended CAC','cac','Local currency')]: charts+=chart(g,'discount_pp',col,title,'Discount (%)',ylabel)
        sections.append('<section><h2>'+html.escape(label)+'</h2><p>Regression: '+('enabled' if c.discount_used else html.escape(str(c.exclusion_reason)))+' · coefficient: '+fmt(coef,4)+'</p>'+table(['Relationship','Matched days','Pearson r','Spearman r'],rows)+'<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px">'+charts+'</div></section>')
    pd.DataFrame(relationships).to_csv(out/'discount_relationships.csv',index=False)
    pd.DataFrame(weeks).to_csv(out/'discount_weekly.csv',index=False)
    return '<section><h2>Discount analysis</h2><p>Redeemed discount depth, not promotional messaging. Equal-weight daily averages; missing discounts excluded. Correlations use matched finite daily observations (minimum 3, nonconstant variables); small samples are unstable. Projected CAC uses included channel spend / projected cohort OP. Latest calendar week may be partial. Associations are not causal.</p>'+table(['Market','Coverage','Observed days','Historical avg (%)','Latest week','Latest avg (%)','Previous avg (%)','Change (pp)','Latest observed / days','Regression used','QS per +1pp','Latest raw discount QS','Latest allocated discount QS'],summary)+'</section>'+''.join(sections)
