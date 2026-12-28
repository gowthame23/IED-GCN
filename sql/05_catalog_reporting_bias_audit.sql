-- 05_catalog_reporting_bias_audit.sql
-- Audits reporting bias: comparing event share vs fatality share and examining source concentrations.

WITH source_metrics AS (
    SELECT 
        source_name,
        COUNT(*) AS reported_events,
        ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM landslides), 2) AS pct_of_all_events,
        SUM(fatality_count_imputed) AS total_fatalities_reported,
        SUM(CASE WHEN fatality_count_imputed > 0 THEN 1 ELSE 0 END) AS events_with_fatalities
    FROM landslides
    GROUP BY source_name
)
SELECT 
    source_name,
    reported_events,
    pct_of_all_events,
    CAST(total_fatalities_reported AS INT) AS total_fatalities_reported,
    events_with_fatalities,
    ROUND(100.0 * events_with_fatalities / reported_events, 2) AS fatality_reporting_rate_pct
FROM source_metrics
WHERE reported_events >= 50
ORDER BY reported_events DESC;
