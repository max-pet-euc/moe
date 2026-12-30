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
    coverage=features.groupby(MARKET,as_index=False).agg(days=('date_day','size'),discount_days=('discount_pct','count'),distinct_values=('discount_pct','nunique'))
    coverage['discount_used']=bool(cfg.get('enabled',False)) & coverage['days'].eq(coverage['discount_days']) & coverage['distinct_values'].gt(1)
    features=features.merge(coverage[MARKET+['discount_used']],on=MARKET,how='left',validate='many_to_one')
    return features,coverage
