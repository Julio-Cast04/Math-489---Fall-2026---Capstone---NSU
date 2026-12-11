#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Dec 05 23:48:40 2026

@author: juliocastillo-saldana04
"""

## Note: The code included in this file was used in a Jupiter Notebook file
## through Anaconda, if you wish to have the best possible experience or 
## avoid any possible issues, please transfer this code to a Jupiter Notebook
## file. Some libraries might need to be installed, and some data files will
## be needed to run the plots and certain parts of the code. If you encounter
## any errors try opening a Jupiter Notebook and running the code there, and make
## sure all files are in the same folder/directory as the current file.

## Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
### Library needed to handle the given files
import xarray as xr
### Library for the coordinate plot
import cartopy as ct
### Widgets 
import ipywidgets as widgets 
from ipywidgets import interactive, interact, fixed
# New library for topological maps 
import cartopy.io.img_tiles as cimgt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# Data
temp_data = xr.open_dataset("rmtempsnew.nc")

## Implement the reduced SVD in python to do a EOF on total precipitation
temp = temp_data["t2m"]
anomaly = (temp - temp.mean(dim="valid_time")).values

## Create Data Matrix
n_time, n_lat, n_lon = anomaly.shape # Obtain the dimensions
X = anomaly.reshape(n_time, n_lat * n_lon)

## Reduced SVD
U, S, Vt = np.linalg.svd(X, full_matrices=False)

## Reshape EOF modes and PCs
eofs = Vt.reshape(-1, n_lat, n_lon) # Make it as we had before we created the data matrix
pcs= U * S # Principal components
variance_explained = (S**2) / np.sum(S**2) # Varience explained

## Create a plot of the EOF and time series 
# Obtain the latitude and longitude
latitudes = temp_data["latitude"].values
longitudes = temp_data["longitude"].values

# Obtain the first EOF, PC and also the variance explained by this
eof1 = eofs[0]             # Shape: (19, 10)
pc1 = pcs[:, 0]            # Shape: (2089,)
var_exp = variance_explained[0] * 100

# Create the axes and figure 
fig, axes = plt.subplots(nrows =2, figsize = (12.75, 7.25),constrained_layout=True)
## We will first create the heat map
mesh = axes[0].pcolormesh(longitudes, latitudes, eof1 , cmap='viridis')
color_bar = fig.colorbar(mesh, ax=axes[0], label= "EOF Magnitude")
axes[0].set_title(f'EOF 1 Pattern ({var_exp:.1f}% Variance Explained)', fontsize=12.5)
axes[0].set_xlabel('Longitude')
axes[0].set_ylabel('Latitude')
axes[0].grid()

## We will now create the time series for the principal component 
axes[1].plot(pc1, color = "steelblue", linewidth= 1.25)
axes[1].set_title("PC 1 Time Series", fontsize = 12.5)
axes[1].set_xlabel("Time step")
axes[1].set_ylabel("Amplitude")
axes[1].grid()

## Save the plot to share it later on
# plt.savefig('EOF_1_Total_rm_temp_PC1_jccs.png', dpi=250)

# 1. Initialize Google's satellite tile source
topo_tiles = cimgt.GoogleTiles(style="satellite")

# 2. Set up the figure and axes matching the tile projection
fig = plt.figure(figsize=(12.75, 7.25), facecolor="white")
ax = fig.add_subplot(1, 1, 1, projection=topo_tiles.crs)
ax.set_facecolor("white")

# 3. Add the satellite map background tiles
# (Zoom level 8 is ideal for a regional view of Colorado without over-downloading)
ax.add_image(topo_tiles, 8)

# 4. Set the bounding box (using the custom Colorado coordinates)
ax.set_extent([-108.0, -105.0, 36.0, 41.5], crs=ccrs.PlateCarree())

# 5. Overlay your EOF data heatmap
# alpha=0.55 lets the detailed satellite photography peek through underneath
mesh = ax.pcolormesh(longitudes,latitudes,eof1, cmap="viridis", 
    alpha=0.40, transform=ccrs.PlateCarree(),)

# 6. Add map overlays (White borders stand out much better against satellite photos)
ax.add_feature(cfeature.STATES, edgecolor="white", facecolor="none", linewidth=0.8)
ax.add_feature(cfeature.BORDERS, linestyle=":", linewidth=0.5, edgecolor="white")

# 7. Add gridlines (explicitly using PlateCarree)
gl = ax.gridlines(draw_labels=True, crs=ccrs.PlateCarree(), linestyle="--", alpha=0.5)
gl.top_labels = False
gl.right_labels = False

# 8. Add colorbar, title, and labels
color_bar = fig.colorbar(mesh, ax=ax, label="EOF Magnitude")
ax.set_title(f"EOF 1 with satellite background ({var_exp:.1f}% Variance Explained)",
    fontsize=13,pad=15,)
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")

# Show/Display the Plot
plt.show()

# Save image
#plt.savefig('EOF_1_Temp_Topo_jccs.png', dpi=250)

## Create a plot of the EOF and time series 
# Obtain the latitude and longitude
latitudes = temp_data["latitude"].values
longitudes = temp_data["longitude"].values

# Obtain the first EOF, PC and also the variance explained by this
eof1 = eofs[0]             # Shape: (19, 10)
pc1 = pcs[:, 0]            # Shape: (2089,)
var_exp = variance_explained[0] * 100

# Create the axes and figure 
fig, ax = plt.subplots(figsize = (12.75, 7.25),subplot_kw={"projection": ct.crs.PlateCarree()})

## Adjust the limits of the plot
min_lat = latitudes.min()
max_lat = latitudes.max()
min_long = longitudes.min()
max_long = longitudes.max()
Adjust_v = 5
ax.set_extent([min_long - Adjust_v, max_long + Adjust_v, min_lat - Adjust_v, max_lat + Adjust_v], crs= ct.crs.PlateCarree())

## We will first create the heat map, adjust it to now match the transformation by the projection we used
mesh = ax.pcolormesh(longitudes, latitudes, eof1 , cmap='viridis', transform = ct.crs.PlateCarree())

## We will now add map features 
ax.add_feature(ct.feature.COASTLINE, linewidth=1.0)
ax.add_feature(ct.feature.BORDERS, linestyle=":", linewidth=0.5)
ax.add_feature(ct.feature.LAND, facecolor="lightgray", alpha=0.3)
ax.add_feature(ct.feature.STATES, facecolor= "palegoldenrod", alpha =0.175)

# Add latitude / longitude gridlines with labels
ax.gridlines(draw_labels=True, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")

# Add a color bar, title, and then labels
color_bar = fig.colorbar(mesh, ax=ax, label= "EOF Magnitude")
ax.set_title(f'EOF 1 Pattern ({var_exp:.1f}% Variance Explained)', fontsize=12.5)
ax.set_xlabel('Longitude')
ax.set_ylabel('Latitude')

### Latitudes and longitudes
latitudes = temp_data["latitude"].values
longitudes = temp_data["longitude"].values

## EOFs, PCs, and the variance explained
eof1 = eofs[0] 
pc1 = pcs[:, 0]  
var_exp = variance_explained[0] * 100

## Google's satellite image
topo_tiles = cimgt.GoogleTiles(style="satellite") # Use satellite image

## Create the figure and axes
fig = plt.figure(figsize=(12.75, 7.25)) # Figure
ax = fig.add_subplot(1, 1, 1, projection=topo_tiles.crs) # (nrows, ncols, index, the projection we are using)
# We will use the topo_tiles from above and the crs (coordinate reference system associated with the image)


## Now, we will add the image to the axes
ax.add_image(topo_tiles, 8) # The 8 is the levels, which refers to the detail in our image

## Let's adjust the limits of our plot using the max/min of latitudes and longitudes
min_lat = latitudes.min()
max_lat = latitudes.max()
min_long = longitudes.min()
max_long = longitudes.max()
Adjust_v = 5
ax.set_extent([min_long - Adjust_v, max_long + Adjust_v, min_lat - Adjust_v, max_lat + Adjust_v,],crs=ct.crs.PlateCarree(),)

## Create the heatmap
mesh = ax.pcolormesh(longitudes,latitudes,eof1, cmap="viridis", alpha=0.55,transform=ct.crs.PlateCarree(),) # Alpha controls the transparency

## Add map features, such as coastiles, borders, and a states
ax.add_feature(ct.feature.COASTLINE, linewidth=1.0, edgecolor="black")
ax.add_feature(ct.feature.BORDERS, linestyle=":", linewidth=0.5, edgecolor="black")
ax.add_feature(ct.feature.STATES, edgecolor="black", linewidth=0.7)

## Add labels for the latitude and longitude gridlines 
ax.gridlines(draw_labels=True, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")


## Add the color bar, the title, and the labels for the horizontal and vertical axis
color_bar = fig.colorbar(mesh, ax=ax, label="EOF Magnitude") # Color bar
ax.set_title(f"EOF 1 Heatmap with Satellite Background ({var_exp:.1f}% Variance Explained)",fontsize=12.5,) # Title
ax.set_xlabel("Longitude") # Horizontal axis label
ax.set_ylabel("Latitude") # Vertical axis label

# Save image
#plt.savefig('EOF_1_High_Q_Temp_Cart_Topo_jccs.png', dpi=250)

## End of file