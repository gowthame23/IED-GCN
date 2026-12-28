-- 01_temporal_and_seasonal_distribution.sql
-- Computes annual and seasonal event frequencies, fatality sums, and Year-over-Year (YoY) event growth.

WITH yearly_summary AS (
    SELECT 
        year,
        COUNT(*) AS total_events,
        SUM(fatality_count_imputed) AS total_fatalities,
        ROUND(AVG(fatality_count_imputed), 2) AS avg_fatalities_per_event,
        SUM(CASE WHEN is_rainfall_triggered = 1 THEN 1 ELSE 0 END) AS rainfall_triggered_events
    FROM landslides
    -- Focus on 2007-2017 active catalog window (excludes 57 sporadic pre-2007 backfill records from 1988-2006)
    WHERE year IS NOT NULL AND year >= 2007 AND year <= 2017
    GROUP BY year
),
yoy_metrics AS (
    SELECT 
        year,
        total_events,
        total_fatalities,
        avg_fatalities_per_event,
        rainfall_triggered_events,
        ROUND(100.0 * rainfall_triggered_events / total_events, 2) AS rainfall_trigger_pct,
        LAG(total_events, 1) OVER (ORDER BY year) AS prev_year_events,
        ROUND(100.0 * (total_events - LAG(total_events, 1) OVER (ORDER BY year)) / 
              NULLIF(LAG(total_events, 1) OVER (ORDER BY year), 0), 2) AS yoy_event_growth_pct
    FROM yearly_summary
)
SELECT * FROM yoy_metrics ORDER BY year;
