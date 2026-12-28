# Power BI & Tableau Public Build Guide: Geospatial Landslide Risk Intelligence

## 0. Configuring the Power BI Project (`DataFolder`)
When opening `dashboard/pbip/landslide-risk-analytics.pbip` in Power BI Desktop, update the `DataFolder` expression in `dashboard/pbip/landslide-risk-analytics.SemanticModel/definition/expressions.tmdl` (or via **Transform data -> Manage Parameters**) from the placeholder path `C:\path\to\landslide\dashboard\bi_exports` to the absolute path of your local `dashboard/bi_exports` directory after running the pipeline (`python scripts/run_pipeline.py` and `python scripts/generate_dashboard_assets.py`).

## 1. Data Ingestion Architecture
Import the 5 conformed tables located in `dashboard/bi_exports/`:
1. `fact_landslides.csv` (Fact Table, Grain: 1 Landslide Incident)
2. `dim_date.csv` (Conformed Date Dimension)
3. `dim_country.csv` (Administrative Boundary Dimension)
4. `dim_trigger.csv` (Controlled Trigger Vocabulary)
5. `dim_category.csv` (Landslide Morphology Category)

## 2. Power BI Data Model & Relationships
In Model View, configure single-direction 1-to-Many relationships:
- `dim_date[date_key]` 1 -> * `fact_landslides[date_key]`
- `dim_country[country_key]` 1 -> * `fact_landslides[country_key]`
- `dim_trigger[trigger_key]` 1 -> * `fact_landslides[trigger_key]`
- `dim_category[category_key]` 1 -> * `fact_landslides[category_key]`

## 3. Power BI DAX Measures

```dax
Total_Incidents = 
COUNTROWS(fact_landslides)

Total_Fatalities = 
SUM(fact_landslides[fatality_count])

Fatal_Incidents_Count = 
CALCULATE(
    COUNTROWS(fact_landslides),
    fact_landslides[fatality_count] > 0
)

Case_Fatality_Rate_Pct = 
DIVIDE([Fatal_Incidents_Count], [Total_Incidents], 0) * 100

Average_Fatalities_Per_Fatal_Event = 
DIVIDE([Total_Fatalities], [Fatal_Incidents_Count], 0)

Rainfall_Trigger_Share_Pct = 
DIVIDE(
    CALCULATE([Total_Incidents], dim_trigger[trigger_name] IN {"rain", "downpour", "monsoon", "continuous_rain"}),
    [Total_Incidents],
    0
) * 100

Effective_Window_Incidents = 
CALCULATE(
    [Total_Incidents],
    dim_date[year] >= 2010 && dim_date[year] <= 2017
)
```

## 4. Visual Layout Specifications
- **Page 1: Global Risk & Spatial Density:** Map visual with lat/lon coordinates binned by `fatality_count`; slicers for Year, Season, and Location Accuracy.
- **Page 2: Seasonality & Meteorological Triggers:** Line chart of monthly incident counts overlaid with rainfall trigger percentage; bar chart of top triggers sorted by `Case_Fatality_Rate_Pct`.
- **Page 3: Reporting Bias & Vulnerability:** Scatter plot of Event Share vs Fatality Share by Country; Gini inequality callout card.
