# IED-GCN input data

| File | Contents |
|---|---|
| `features.npy` | `float32` array, shape `(556, 1885, 16)`: a 556 x 1885 raster grid with 16 conditioning factors per cell |
| `labels.npy` | `int16` array, shape `(556, 1885)`: landslide labels for the same grid |
| `profile.json` | GeoTIFF profile of the grid: CRS *Xian 1980 / 3-degree Gauss-Kruger CM 111E* |

The 16 factors come from these source rasters (file prefix `sx_`): aspect, elevation, fault, landuse, lithology, NDVI, plan curvature, profile curvature, rainfall, river, road, roughness, slope, SPI, terrain, TWI.

**Location (verified from `profile.json`):** the grid covers latitude 30.92-31.06 N, longitude 110.31-110.88 E, about 54 km x 16 km at 28.5 m cells. This is the Zigui-Badong area of the Three Gorges Reservoir, Hubei, China: the same study area as the reference paper (Li et al., *IED-GCN*, IEEE TGRS vol. 63, 2025). The `sx_` prefix most likely stands for *Sanxia* (Three Gorges).

**Who provided the files: not recorded.** It is not the paper's exact dataset: `results/comparison.md` lists the paper's published numbers as being on different data. Describe it as "a 16-factor raster dataset of the same Three Gorges study area", not as the paper's own data.

The original rasters are kept outside this repository (moved to `archive/removed_from_final_2026-12-14/landslide/_extracted_dataset/`, 87 MB), and the script that stacked them into `features.npy` is not in the repository.
