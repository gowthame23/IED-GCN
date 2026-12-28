# Data quality report: NASA Global Landslide Catalog

**Rows checked:** 11,033  
**Rules:** 8  
**Rules with no problems:** 3  
**Rules that found problems:** 5  

---

## 1. Results by rule

| Rule | What it checks | Level | Rows | % | Result |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `DQ_001_REQUIRED_FIELDS` | Key columns are filled in | ERROR | 0 | 0.0% | PASSED |
| `DQ_002_EXACT_DUPLICATE_IDS` | No repeated event_id | ERROR | 0 | 0.0% | PASSED |
| `DQ_003_NEAR_DUPLICATES` | Same date and within ~1 km | WARNING | 307 | 2.78% | FLAGGED |
| `DQ_004_COORDINATE_BOUNDS` | Latitude and longitude are valid | ERROR | 0 | 0.0% | PASSED |
| `DQ_005_LOCATION_ACCURACY_TIERS` | Location is rough (worse than 10 km) | INFO | 2,849 | 25.82% | FLAGGED |
| `DQ_006_TAXONOMY_VALIDATION` | Unknown cause or type values | WARNING | 164 | 1.49% | FLAGGED |
| `DQ_007_CASUALTY_REPORTING_INTEGRITY` | Death or injury count missing | INFO | 7,059 | 63.98% | FLAGGED |
| `DQ_008_COUNTRY_COMPLETENESS` | Country missing | WARNING | 1,562 | 14.16% | FLAGGED |

---

## 2. What I found and what I did about it

### Near-duplicates
- No `event_id` appears twice, but **307 rows** (141 groups) are on the same date and within about 1 km of each other.
- **What I did:** flagged them but kept them. One storm can cause several separate landslides close together, so these are not clearly duplicates.

### Missing death and injury counts
- **No death count:** 1,385 rows (12.55%).
- **No injury count:** 5,674 rows (51.43%).
- **What I did:** I don't quietly treat missing as zero. Death numbers are shown both ways (only reported rows, and missing as zero), and *did anyone die* is kept apart from *how many died*.

### Location accuracy
- **Rough locations (worse than 10 km, or unknown):** 2,849 rows (25.82%), mostly 25 km to 250 km.
- **What I did:** counted them and listed this as a limit. The hotspot maps do not filter by accuracy yet, so small-area hotspots should be read with care.

### Missing countries
- **No country in the raw data:** 1,562 rows (14.16%).
- **What I did:** found the country from each point using Natural Earth borders (GeoPandas). If the point falls outside every border (for example on the coast), I match country or state names in the text. Each row records which method was used.