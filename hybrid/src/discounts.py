"""Same-day redeemed discount proxy; not a causal promotional effect."""
import pandas as pd
from .load_data import KEYS, MARKET

def attach_discounts(features, root, settings):
    cfg=settings.get('discounts', {})
    if not cfg.get('enabled', False):
        features=features.assign(discount_pct=float('nan'))
    else:
        raw=pd.read_csv(root/cfg['file'], dtype={'discount_pct':'string'})
        raw=raw[KEYS+['discount_pct']].copy()
        raw['date_day']=pd.to_datetime(raw['date_day'],errors='raise').dt.normalize()
        for c in MARKET: raw[c]=raw[c].astype('string').str.strip().str.lower()
        s=raw['discount_pct'].str.strip()
        # Both 47.5% and bare 47.5 mean percentage points.
        raw['discount_pct']=pd.to_numeric(s.str.rstrip('%'),errors='raise')/100
        if raw['discount_pct'].dropna().lt(0).any() or raw['discount_pct'].dropna().gt(1).any(): raise ValueError('Discount outside 0–100%')
        if raw[KEYS].isna().any().any() or raw.duplicated(KEYS).any(): raise ValueError('Missing or duplicate discount keys')
        features=features.merge(raw,on=KEYS,how='left',validate='one_to_one')
    features['discount_pct']=features['discount_pct'].astype(float)
    coverage=features.groupby(MARKET,as_index=False).agg(days=('date_day','size'),discount_days=('discount_pct','count'),distinct_values=('discount_pct','nunique'),discount_reference=('discount_pct','mean'))
    observed=features.loc[features['discount_pct'].notna()].groupby(MARKET,as_index=False).agg(first_discount_date=('date_day','min'),last_discount_date=('date_day','max'))
    coverage=coverage.merge(observed,on=MARKET,how='left')
    coverage['coverage_pct']=100*coverage['discount_days']/coverage['days']
    def reason(r):
        if not cfg.get('enabled',False): return 'disabled'
        if r['days'] < int(settings['minimum_training_days']): return 'insufficient training days'
        if r['discount_days']==0: return 'no discount data'
        if r['discount_days'] < int(cfg.get('minimum_days',60)): return 'insufficient discount days'
        if r['distinct_values'] < int(cfg.get('minimum_distinct_values',5)): return 'insufficient distinct values'
        return ''
    coverage['exclusion_reason']=coverage.apply(reason,axis=1)
    coverage['discount_used']=coverage['exclusion_reason'].eq('')
    features=features.merge(coverage[MARKET+['discount_used','discount_reference']],on=MARKET,how='left',validate='many_to_one')
    features['discount_centered']=(features['discount_pct']-features['discount_reference']).fillna(0)
    features['discount_missing']=features['discount_pct'].isna().astype(float)
    return features,coverage
