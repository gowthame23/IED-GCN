# Star Schema Dimensional Model: Geospatial Landslide Analytics

## Grain
One row in `fact_landslides` represents a discrete, georeferenced landslide or mass-movement incident recorded in the NASA catalog.

## Schema Relationships
- `fact_landslides.date_key` (N) -> `dim_date.date_key` (1)
- `fact_landslides.country_key` (N) -> `dim_country.country_key` (1)
- `fact_landslides.trigger_key` (N) -> `dim_trigger.trigger_key` (1)
- `fact_landslides.category_key` (N) -> `dim_category.category_key` (1)

## Additive & Semi-Additive Metrics
- `fatality_count`: Additive count of mortalities.
- `injury_count`: Additive count of injuries.
- `quake_linked_flag`: Semi-additive flag indicating temporal-spatial linkage with USGS M6+ earthquake.
