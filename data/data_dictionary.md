# Data Dictionary: NASA Global Landslide Catalog (Cleaned Analytical Table)

| Column Name | Data Type | Description | Cleaning / Imputation Rule |
| :--- | :--- | :--- | :--- |
| `event_id` | INTEGER | Unique identifier for each landslide event | Primary Key; verified 0 duplicates across 11,033 records |
| `event_date` | TEXT | Original date string from NASA catalog | Preserved original format |
| `parsed_date` | TIMESTAMP | ISO standardized datetime representation | Validated datetime parser |
| `year` | INTEGER | Calendar year of event occurrence | Extracted (1988–2017) |
| `month` | INTEGER | Numerical calendar month (1–12) | Extracted |
| `month_name` | TEXT | Full English month name | Derived (e.g., July, August) |
| `day_of_week` | TEXT | Day of the week | Derived (e.g., Monday, Saturday) |
| `season` / `hemisphere_aware_season` | TEXT | Hemisphere-aware meteorological season | Southern Hemisphere (`latitude < 0`) seasons inverted relative to Northern Hemisphere (`Winter`, `Spring`, `Summer`, `Fall`) |
| `country_name` / `assigned_country` | TEXT | Standardized sovereign state/country name | `9,471` retained from catalog, `1,527` resolved via Natural Earth Point-in-Polygon, `13` via regex fallback, `22` retained as `unknown` |
| `country_code` | TEXT | ISO alpha-2 country code | Imputed alongside country name |
| `location_description`| TEXT | Textual description of landmark/region | Trimmed |
| `location_accuracy` | TEXT | Precision radius of geospatial coordinates | (e.g., exact, 5km, 25km, 100km) |
| `latitude` | REAL | Decimal degrees latitude | Validated in [-90.0, 90.0] |
| `longitude` | REAL | Decimal degrees longitude | Validated in [-180.0, 180.0] |
| `landslide_category` | TEXT | Physical failure taxonomy | Normalized to lowercase (landslide, mudslide, rock_fall, complex, debris_flow, etc.) |
| `landslide_trigger` | TEXT | Primary geomorphological or meteorological cause | Normalized (downpour, rain, continuous_rain, tropical_cyclone, monsoon, earthquake, mining, etc.) |
| `is_rainfall_triggered` | INTEGER | Binary flag indicating hydrometeorological trigger | 1 if downpour/rain/cyclone/monsoon/flood; 0 otherwise |
| `landslide_size` | TEXT | Volumetric/spatial size classification | Normalized (small, medium, large, very_large, catastrophic, unknown) |
| `landslide_setting` | TEXT | Physical terrain setting | Normalized (mine, natural_slope, above_road, urban, etc.) |
| `fatality_count` | REAL | Raw count of recorded deaths | Null in 1,385 records where fatalities were not specifically documented |
| `fatality_reported_flag`| INTEGER | Indicator if fatalities were actively recorded | 1 if fatality_count was non-null; 0 if omitted/unreported |
| `fatality_count_imputed`| REAL | Imputed fatalities for quantitative aggregations | Null values replaced with 0.0 |
| `injury_count` | REAL | Raw count of recorded injuries | Null in 5,674 records |
| `injury_reported_flag` | INTEGER | Indicator if injuries were actively recorded | 1 if non-null; 0 otherwise |
| `injury_count_imputed` | REAL | Imputed injuries | Null values replaced with 0.0 |
| `total_casualties` | REAL | Sum of imputed fatalities and injuries | Derived: fatality_count_imputed + injury_count_imputed |
| `source_name` | TEXT | Primary reporting outlet or agency | Attributed source (e.g., BBC, Reuters, local news) |
