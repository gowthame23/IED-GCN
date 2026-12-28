-- 04_deadliest_events_ranking.sql
-- Retrieves the 15 deadliest landslide catastrophes recorded in the NASA catalog.

SELECT 
    DENSE_RANK() OVER (ORDER BY fatality_count_imputed DESC) AS casualty_rank,
    event_id,
    parsed_date,
    country_name,
    location_description,
    landslide_trigger,
    landslide_size,
    CAST(fatality_count_imputed AS INT) AS fatalities,
    CAST(injury_count_imputed AS INT) AS injuries,
    CAST(total_casualties AS INT) AS total_casualties,
    source_name
FROM landslides
ORDER BY fatality_count_imputed DESC, injury_count_imputed DESC
LIMIT 15;
