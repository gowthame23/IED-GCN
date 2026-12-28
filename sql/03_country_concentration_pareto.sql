-- 03_country_concentration_pareto.sql
-- Evaluates Pareto concentration (80/20 rule) of landslide hazard and fatalities across sovereign nations.

WITH country_aggregation AS (
    SELECT 
        country_name,
        COUNT(*) AS event_count,
        CAST(SUM(fatality_count_imputed) AS INT) AS total_fatalities
    FROM landslides
    WHERE country_name != 'Unknown / Unspecified'
    GROUP BY country_name
),
ranked_countries AS (
    SELECT 
        country_name,
        event_count,
        total_fatalities,
        SUM(event_count) OVER (ORDER BY event_count DESC) AS cumulative_events,
        ROUND(100.0 * SUM(event_count) OVER (ORDER BY event_count DESC) / 
              (SELECT SUM(event_count) FROM country_aggregation), 2) AS cumulative_event_pct,
        SUM(total_fatalities) OVER (ORDER BY total_fatalities DESC) AS cumulative_fatalities,
        ROUND(100.0 * SUM(total_fatalities) OVER (ORDER BY total_fatalities DESC) / 
              NULLIF((SELECT SUM(total_fatalities) FROM country_aggregation), 0), 2) AS cumulative_fatality_pct,
        DENSE_RANK() OVER (ORDER BY event_count DESC) AS rank_by_events,
        DENSE_RANK() OVER (ORDER BY total_fatalities DESC) AS rank_by_fatalities
    FROM country_aggregation
)
SELECT 
    country_name,
    event_count,
    rank_by_events,
    cumulative_event_pct,
    total_fatalities,
    rank_by_fatalities
FROM ranked_countries
WHERE rank_by_events <= 15 OR rank_by_fatalities <= 10
ORDER BY event_count DESC;
