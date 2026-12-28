-- 02_trigger_and_fatality_impact.sql
-- Analyzes event frequency and lethality metrics grouped by landslide trigger.

WITH trigger_stats AS (
    SELECT 
        landslide_trigger,
        COUNT(*) AS event_count,
        ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM landslides), 2) AS event_share_pct,
        CAST(SUM(fatality_count_imputed) AS INT) AS total_fatalities,
        ROUND(100.0 * SUM(fatality_count_imputed) / (SELECT SUM(fatality_count_imputed) FROM landslides), 2) AS fatality_share_pct,
        ROUND(AVG(fatality_count_imputed), 2) AS mean_fatalities,
        MAX(fatality_count_imputed) AS max_single_event_fatalities,
        SUM(CASE WHEN fatality_count_imputed > 0 THEN 1 ELSE 0 END) AS fatal_event_count,
        ROUND(100.0 * SUM(CASE WHEN fatality_count_imputed > 0 THEN 1 ELSE 0 END) / COUNT(*), 2) AS lethality_rate_pct
    FROM landslides
    GROUP BY landslide_trigger
)
SELECT 
    landslide_trigger,
    event_count,
    event_share_pct,
    total_fatalities,
    fatality_share_pct,
    mean_fatalities,
    max_single_event_fatalities,
    fatal_event_count,
    lethality_rate_pct
FROM trigger_stats
ORDER BY event_count DESC;
