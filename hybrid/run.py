"""Run from repository root: python -m hybrid.run"""
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
from .src.load_data import load_settings,load_inputs
from .src.validate_data import validate,prepare
from .src.coverage_report import coverage_summary
from .src.build_features import build_features
from .src.discounts import attach_discounts
from .src.fit_model import fit_markets
from .src.allocate_qs import allocate_periods,aggregate_reporting
from .src.project_outcomes import project_outcomes
from .src.build_report import build_report
from .src.discount_report import discount_report
from .src.periods import frequency, period_start

def create_run_output(root):
    base = root / 'hybrid' / 'outputs'
    base.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_UTC')
    attempt = 0
    while True:
        out = base / (stamp if attempt == 0 else f'{stamp}_{attempt:02d}')
        try:
            out.mkdir(exist_ok=False)
            return out
        except FileExistsError:
            attempt += 1


def main():
    root=Path(__file__).resolve().parent.parent
    settings=load_settings(root)
    out=create_run_output(root)
    print('Run output folder:', out)
    channels,constraints,targets=load_inputs(root,settings)
    channels,targets,excluded=prepare(channels,constraints,targets,settings)
    excluded.to_csv(out/'excluded_channels.csv',index=False)
    coverage_summary(channels,targets,excluded).to_csv(out/'coverage_report.csv',index=False)
    if not excluded.empty:
        print(f'WARNING: {int(excluded["rows"].sum())} channel rows excluded; see {out / "excluded_channels.csv"}')
    errors,warnings,checks=validate(channels,constraints,targets,settings)
    pd.DataFrame([{'level':'error','message':x} for x in errors]+[{'level':'warning','message':x} for x in warnings],columns=['level','message']).to_csv(out/'validation_report.csv',index=False)
    checks.to_csv(out/'floor_checks.csv',index=False)
    for warning in warnings:print('WARNING:',warning)
    if errors:
        for error in errors:print('ERROR:',error)
        raise ValueError(f"{len(errors)} validation error(s); see {out / 'validation_report.csv'}")
    features,_=build_features(channels,constraints,targets,settings)
    features,discount_coverage=attach_discounts(features,root,settings)
    for _,r in discount_coverage.loc[~discount_coverage['discount_used']].iterrows():
        print(f"Discount feature not used: {r['country_code']}/{r['brand']} ({r['discount_days']}/{r['days']} days, {r['distinct_values']} distinct values): {r['exclusion_reason']}")
    features.to_csv(out/'features.csv',index=False)
    daily_fit,coefficients,market_status=fit_markets(features,settings)
    discount_coefficients=coefficients.loc[coefficients['feature'].eq('discount_centered'),['country_code','brand','coefficient']].rename(columns={'coefficient':'discount_coefficient'}) if not coefficients.empty else pd.DataFrame(columns=['country_code','brand','discount_coefficient'])
    discount_coverage=discount_coverage.merge(discount_coefficients,on=['country_code','brand'],how='left')
    discount_coverage.to_csv(out/'discount_coverage.csv',index=False)
    market_status.to_csv(out/'market_status.csv',index=False)
    for _, item in market_status.loc[market_status['status'] != 'valid'].iterrows():
        print(f"WARNING: {item['country_code']}/{item['brand']}: {item['reason']}")
    daily_fit.to_csv(out/'model_diagnostics_daily.csv',index=False)
    coefficients.to_csv(out/'model_coefficients.csv',index=False)
    valid=market_status.loc[market_status['status']=='valid',['country_code','brand']]
    valid_channels=channels.merge(valid,on=['country_code','brand'],how='inner')
    valid_targets=targets.merge(valid,on=['country_code','brand'],how='inner')
    allocation_daily=allocate_periods(valid_channels,constraints,valid_targets,daily_fit,settings)
    allocation_daily.to_csv(out/'channel_daily_modelled.csv',index=False)
    allocation=aggregate_reporting(allocation_daily,settings)
    actuals=valid_targets.copy()
    actuals['period_start']=period_start(actuals['date_day'],frequency(settings,'reporting'))
    actuals=actuals.groupby(['country_code','brand','period_start'],as_index=False).agg(
        actual_qs=('actual_qs',lambda x:x.sum(min_count=1)),
        actual_cp=('actual_cp',lambda x:x.sum(min_count=1)),
        actual_op=('actual_op',lambda x:x.sum(min_count=1)),
        actual_op_projection=('actual_op_projection',lambda x:x.sum(min_count=len(x))),
        actual_cp_projection=('actual_cp_projection',lambda x:x.sum(min_count=len(x))))
    actuals.to_csv(out/'actuals_by_period.csv',index=False)
    projections=project_outcomes(allocation,settings,root,actuals=actuals)
    if not projections.empty:
        projections=projections.merge(constraints[['channel','attributed_source']],on='channel',how='left',validate='many_to_one')
    projections.to_csv(out/'channel_report.csv',index=False)
    discount_html=discount_report(features,channels,discount_coverage,allocation_daily,out)
    build_report(projections,out/'report.html',settings,market_status=market_status,actuals=actuals,discount_html=discount_html)
    print('Hybrid run complete:',out/'report.html')

if __name__=='__main__':main()
