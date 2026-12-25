"""Monthly covariates and one-month lags."""
import calendar
import pandas as pd

MONTHS={name:i for i,name in enumerate(calendar.month_abbr) if name}

def monthly_records(raw):
    d=raw[(raw.sheet=='by month')&raw.year.notna()].copy()
    d['month_number']=d['month'].str[:3].str.title().map(MONTHS)
    if d.month_number.isna().any():raise ValueError('Unrecognized rainfall month label')
    d['year']=d.year.astype(int);d['month_number']=d.month_number.astype(int)
    if d.duplicated(['year','month_number']).any():raise ValueError('Duplicate rainfall year-month; do not average conflicting sources')
    if (d.rainfall.dropna()<0).any():raise ValueError('Negative rainfall value')
    d['month_start']=pd.to_datetime(dict(year=d.year,month=d.month_number,day=1))
    d=d.sort_values('month_start')
    return d.rename(columns={'rainfall':'rainfall_month_total_source_units'})

def join_monthly(d,monthly):
    d=d.copy();d['month_start']=pd.to_datetime(d.behavioral_date).dt.to_period('M').dt.start_time
    cols=['month_start','rainfall_month_total_source_units','record_id','source_id']
    d=d.merge(monthly[cols],on='month_start',how='left',validate='many_to_one')
    previous=monthly[cols].copy();previous['month_start']+=pd.offsets.MonthBegin(1)
    previous=previous.rename(columns={'rainfall_month_total_source_units':'previous_month_rainfall_source_units',
        'record_id':'previous_month_record_id','source_id':'previous_month_source_id'})
    d=d.merge(previous,on='month_start',how='left',validate='many_to_one')
    d['weather_scope']='Shared station/month context; no plot-specific weather assigned'
    d['current_month_usage']='Retrospective only: complete monthly total contains future weather relative to a daily observation'
    return d
