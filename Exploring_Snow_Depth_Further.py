#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec 07 00:41:09 2026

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
import xarray as xr
### Library for the coordinate plot
import cartopy as ct
import cartopy.io.img_tiles as cimgt
import matplotlib.dates as mdates

## Total precipitation
total_precip = xr.open_dataset("rmtotalprecipnew.nc")
## Snow Depth
snow_depth = xr.open_dataset("rmsnowdpthnew.nc")
## Temperatures
temperatures = xr.open_dataset("rmtempsnew.nc")
## Run off
run_off = xr.open_dataset("rmrunoffnew.nc")
## Snow Melt 
snow_melt = xr.open_dataset("rmsnowmeltnew.nc")
## Snow Rate 
snow_rate = xr.open_dataset("rmsnowratenew.nc")
## Lake Mead 
lake_mead = pd.read_csv("49.csv")

######## SVDs and EOFs

## Implement the reduced SVD in python to do a EOF 
sd_s = snow_depth['sd']
anomaly = sd_s - sd_s.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
seasonality = anomaly.groupby("valid_time.month").mean("valid_time")
## Now take out seasonality from our anomaly
anomaly = anomaly.groupby("valid_time.month") - seasonality

## Conver to a numpy array for the SVD
anomaly = anomaly.values

## Create Data Matrix
n_time, n_lat, n_lon = anomaly.shape # Obtain the dimensions
X_sd_s = anomaly.reshape(n_time, n_lat * n_lon)

## Reduced SVD
U_sd_s, S_sd_s, Vt_sd_s = np.linalg.svd(X_sd_s, full_matrices=False)

## Reshape EOF modes and PCs
eofs_sd_s = Vt_sd_s.reshape(-1, n_lat, n_lon) # Make it as we had before we created the data matrix
pcs_sd_s = U_sd_s * S_sd_s # Principal components
variance_explained_sd_s = (S_sd_s**2) / np.sum(S_sd_s**2) # Varience explained

# Coordinates
latitudes_snow_depth_s = snow_depth["latitude"].values
longitudes_snow_depth_s = snow_depth["longitude"].values

## EOF 1 Snow Depth with seasonality 

snow_d1 = snow_depth["sd"] # Snow depth data
anomaly =  snow_d1 - snow_d1.mean(dim="valid_time") # Take out the time mean

## Conver to a numpy array for the SVD
anomaly = anomaly.values

## Create Data Matrix
n_time, n_lat, n_lon = anomaly.shape # Obtain the dimensions
X_sd_1 = anomaly.reshape(n_time, n_lat * n_lon)

## Reduced SVD
U_sd_1, S_sd_1, Vt_sd_1 = np.linalg.svd(X_sd_1, full_matrices=False)

## Reshape EOF modes and PCs
eofs_sd_1 = Vt_sd_1.reshape(-1, n_lat, n_lon) # Make it as we had before we created the data matrix
pcs_sd_1 = U_sd_1 * S_sd_1 # Principal components
variance_explained_sd_1 = (S_sd_1**2) / np.sum(S_sd_1**2) # Varience explained

## Use the New EOFs PCs from above:

## Cartopy with Satellite image:
### Latitudes and longitudes
latitudes = total_precip["latitude"].values
longitudes = total_precip["longitude"].values

## EOFs, PCs, and the variance explained
## variable for title and eof 
i = 0
eof1 = eofs_sd_s[i] 
var_exp = variance_explained_sd_s[i]*100

## Google's satellite image
topo_tiles = cimgt.GoogleTiles(style="satellite") # Use satellite image

## Create the figure and axes
fig1 = plt.figure(figsize=(12.75, 7.25)) # Figure
ax1 = fig1.add_subplot(1, 1, 1, projection=topo_tiles.crs) # (nrows, ncols, index, the projection we are using)
# We will use the topo_tiles from above and the crs (coordinate reference system associated with the image)


## Now, we will add the image to the axes
ax1.add_image(topo_tiles, 8) # The 8 is the levels, which refers to the detail in our image

## Let's adjust the limits of our plot using the max/min of latitudes and longitudes
min_lat = latitudes.min()
max_lat = latitudes.max()
min_long = longitudes.min()
max_long = longitudes.max()
Adjust_v = 5
ax1.set_extent([min_long - Adjust_v, max_long + Adjust_v, min_lat - Adjust_v, max_lat + Adjust_v,],crs=ct.crs.PlateCarree(),)

## Create the heatmap
mesh = ax1.pcolormesh(longitudes,latitudes,eof1, cmap="viridis", alpha=0.5,transform=ct.crs.PlateCarree(),) # Alpha controls the transparency

## Add map features, such as coastiles, borders, and a states
ax1.add_feature(ct.feature.COASTLINE, linewidth=1.0, edgecolor="black")
ax1.add_feature(ct.feature.BORDERS, linestyle=":", linewidth=0.5, edgecolor="black")
ax1.add_feature(ct.feature.STATES, edgecolor="black", linewidth=0.7)

## Add labels for the latitude and longitude gridlines 
ax1.gridlines(draw_labels=True, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")


## Add the color bar, the title, and the labels for the horizontal and vertical axis
color_bar = fig1.colorbar(mesh, ax=ax1, label="EOF Magnitude") # Color bar
ax1.set_title(f"EOF {i+1} Heatmap for Snow Depth (Variance Explained: {var_exp:.2f}%)",fontsize=12.5,) # Title
ax1.set_xlabel("Longitude") # Horizontal axis label
ax1.set_ylabel("Latitude") # Vertical axis label

## Plot the PC time series as well:
fig2, ax2 = plt.subplots(figsize=(10.75, 6.25))
pc_c = pcs_sd_s[:,i]
# Obtain the time from the data 
time_vals = snow_depth["valid_time"].values
# Adjust it to show months rather than years
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y')) # Adjust the format to month, year
fig2.autofmt_xdate() # Use this to prevent overlapping or the dates being crowded
ax2.plot(time_vals,pc_c, color = "steelblue", linewidth= 1.25)
ax2.set_title(f"PC{i+1} time series for Snow Depth (without seasonality)")
ax2.set_xlabel("Time")
ax2.set_ylabel("Amplitude")
ax2.grid()
## Add the "rectangle"
ax2.axvspan(time_vals[650], time_vals[900], color='goldenrod', alpha=0.25, label='Highlighted Window')

## Use the New EOFs PCs from above:

## Cartopy with Satellite image:
### Latitudes and longitudes
latitudes = total_precip["latitude"].values
longitudes = total_precip["longitude"].values

## EOFs, PCs, and the variance explained
## variable for title and eof 
i = 0
eof1 = eofs_sd_1[i] 

## Google's satellite image
topo_tiles = cimgt.GoogleTiles(style="satellite") # Use satellite image

## Create the figure and axes
fig1 = plt.figure(figsize=(12.75, 7.25)) # Figure
ax1 = fig1.add_subplot(1, 1, 1, projection=topo_tiles.crs) # (nrows, ncols, index, the projection we are using)
# We will use the topo_tiles from above and the crs (coordinate reference system associated with the image)


## Now, we will add the image to the axes
ax1.add_image(topo_tiles, 8) # The 8 is the levels, which refers to the detail in our image

## Let's adjust the limits of our plot using the max/min of latitudes and longitudes
min_lat = latitudes.min()
max_lat = latitudes.max()
min_long = longitudes.min()
max_long = longitudes.max()
Adjust_v = 5
ax1.set_extent([min_long - Adjust_v, max_long + Adjust_v, min_lat - Adjust_v, max_lat + Adjust_v,],crs=ct.crs.PlateCarree(),)

## Create the heatmap
mesh = ax1.pcolormesh(longitudes,latitudes,eof1, cmap="viridis", alpha=0.5,transform=ct.crs.PlateCarree(),) # Alpha controls the transparency

## Add map features, such as coastiles, borders, and a states
ax1.add_feature(ct.feature.COASTLINE, linewidth=1.0, edgecolor="black")
ax1.add_feature(ct.feature.BORDERS, linestyle=":", linewidth=0.5, edgecolor="black")
ax1.add_feature(ct.feature.STATES, edgecolor="black", linewidth=0.7)

## Add labels for the latitude and longitude gridlines 
ax1.gridlines(draw_labels=True, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")


## Add the color bar, the title, and the labels for the horizontal and vertical axis
color_bar = fig1.colorbar(mesh, ax=ax1, label="EOF Magnitude") # Color bar
ax1.set_title(f"EOF {i+1} Heatmap with Satellite Background for Snow Depth (with seasonality)",fontsize=12.5,) # Title
ax1.set_xlabel("Longitude") # Horizontal axis label
ax1.set_ylabel("Latitude") # Vertical axis label

## Plot the PC time series as well:
fig2, ax2 = plt.subplots(figsize=(10.75, 6.25))
pc_c = pcs_sd_1[:,i]
# Obtain the time from the data 
time_vals = snow_depth["valid_time"].values
# Adjust it to show months rather than years
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y')) # Adjust the format to month, year
fig2.autofmt_xdate() # Use this to prevent overlapping or the dates being crowded
ax2.plot(time_vals,pc_c, color = "steelblue", linewidth= 1.25)
ax2.set_title(f"PC{i+1} time series for Snow Depth (with seasonality)")
ax2.set_xlabel("Time")
ax2.set_ylabel("Amplitude")
ax2.grid()

## EOF 1 Snow Depth without seasonality 

snow_d2 = snow_depth["sd"] # Snow depth data
anomaly =  snow_d2 - snow_d2.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
seasonality = anomaly.groupby("valid_time.dayofyear").mean("valid_time")
## Now take out seasonality from our anomaly
anomaly = anomaly.groupby("valid_time.dayofyear") - seasonality

## Conver to a numpy array for the SVD
anomaly = anomaly.values

## Create Data Matrix
n_time, n_lat, n_lon = anomaly.shape # Obtain the dimensions
X_sd_2 = anomaly.reshape(n_time, n_lat * n_lon)

## Reduced SVD
U_sd_2, S_sd_2, Vt_sd_2 = np.linalg.svd(X_sd_2, full_matrices=False)

## Reshape EOF modes and PCs
eofs_sd_2 = Vt_sd_2.reshape(-1, n_lat, n_lon) # Make it as we had before we created the data matrix
pcs_sd_2 = U_sd_2 * S_sd_2 # Principal components
variance_explained_sd_2 = (S_sd_2**2) / np.sum(S_sd_2**2) # Varience explained

## Snow Melt 

snow_m2 = snow_melt['smlt'] # Snow depth data
anomaly =  snow_m2 - snow_m2.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
seasonality = anomaly.groupby("valid_time.dayofyear").mean("valid_time")
## Now take out seasonality from our anomaly
anomaly = anomaly.groupby("valid_time.dayofyear") - seasonality

## Conver to a numpy array for the SVD
anomaly = anomaly.values

## Create Data Matrix
n_time, n_lat, n_lon = anomaly.shape # Obtain the dimensions
X_sm_2 = anomaly.reshape(n_time, n_lat * n_lon)

## Reduced SVD
U_sm_2, S_sm_2, Vt_sm_2 = np.linalg.svd(X_sm_2, full_matrices=False)

## Reshape EOF modes and PCs
eofs_sm_2 = Vt_sm_2.reshape(-1, n_lat, n_lon) # Make it as we had before we created the data matrix
pcs_sm_2 = U_sm_2 * S_sm_2 # Principal components
variance_explained_sm_2 = (S_sm_2**2) / np.sum(S_sm_2**2) # Varience explained

## Temperature 

temps = temperatures['t2m'] # Snow depth data
anomaly =  temps - temps.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
seasonality = anomaly.groupby("valid_time.dayofyear").mean("valid_time")
## Now take out seasonality from our anomaly
anomaly = anomaly.groupby("valid_time.dayofyear") - seasonality

## Conver to a numpy array for the SVD
anomaly = anomaly.values

## Create Data Matrix
n_time, n_lat, n_lon = anomaly.shape # Obtain the dimensions
X_temp_2 = anomaly.reshape(n_time, n_lat * n_lon)

## Reduced SVD
U_temp_2, S_temp_2, Vt_temp_2 = np.linalg.svd(X_temp_2, full_matrices=False)

## Reshape EOF modes and PCs
eofs_temp_2 = Vt_temp_2.reshape(-1, n_lat, n_lon) # Make it as we had before we created the data matrix
pcs_temp_2 = U_temp_2 * S_temp_2 # Principal components
variance_explained_temp_2 = (S_temp_2**2) / np.sum(S_temp_2**2) # Varience explained

## Run Off 

ro = run_off['avg_rorwe'] # Snow depth data
anomaly =  ro - ro.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
seasonality = anomaly.groupby("valid_time.dayofyear").mean("valid_time")
## Now take out seasonality from our anomaly
anomaly = anomaly.groupby("valid_time.dayofyear") - seasonality

## Conver to a numpy array for the SVD
anomaly = anomaly.values

## Create Data Matrix
n_time, n_lat, n_lon = anomaly.shape # Obtain the dimensions
X_ro_2 = anomaly.reshape(n_time, n_lat * n_lon)

## Reduced SVD
U_ro_2, S_ro_2, Vt_ro_2 = np.linalg.svd(X_ro_2, full_matrices=False)

## Reshape EOF modes and PCs
eofs_ro_2 = Vt_ro_2.reshape(-1, n_lat, n_lon) # Make it as we had before we created the data matrix
pcs_ro_2 = U_ro_2 * S_ro_2 # Principal components
variance_explained_ro_2 = (S_ro_2**2) / np.sum(S_ro_2**2) # Varience explained

## Use the New EOFs PCs from above:

## Cartopy with Satellite image:
### Latitudes and longitudes
latitudes = total_precip["latitude"].values
longitudes = total_precip["longitude"].values

## EOFs, PCs, and the variance explained
## variable for title and eof 
i = 0
eof1 = eofs_ro_2[i] 
var_exp = variance_explained_ro_2[i]*100

## Google's satellite image
topo_tiles = cimgt.GoogleTiles(style="satellite") # Use satellite image

## Create the figure and axes
fig1 = plt.figure(figsize=(12.75, 7.25)) # Figure
ax1 = fig1.add_subplot(1, 1, 1, projection=topo_tiles.crs) # (nrows, ncols, index, the projection we are using)
# We will use the topo_tiles from above and the crs (coordinate reference system associated with the image)


## Now, we will add the image to the axes
ax1.add_image(topo_tiles, 8) # The 8 is the levels, which refers to the detail in our image

## Let's adjust the limits of our plot using the max/min of latitudes and longitudes
min_lat = latitudes.min()
max_lat = latitudes.max()
min_long = longitudes.min()
max_long = longitudes.max()
Adjust_v = 5
ax1.set_extent([min_long - Adjust_v, max_long + Adjust_v, min_lat - Adjust_v, max_lat + Adjust_v,],crs=ct.crs.PlateCarree(),)

## Create the heatmap
mesh = ax1.pcolormesh(longitudes,latitudes,eof1, cmap="viridis", alpha=0.5,transform=ct.crs.PlateCarree(),) # Alpha controls the transparency

## Add map features, such as coastiles, borders, and a states
ax1.add_feature(ct.feature.COASTLINE, linewidth=1.0, edgecolor="black")
ax1.add_feature(ct.feature.BORDERS, linestyle=":", linewidth=0.5, edgecolor="black")
ax1.add_feature(ct.feature.STATES, edgecolor="black", linewidth=0.7)

## Add labels for the latitude and longitude gridlines 
ax1.gridlines(draw_labels=True, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")


## Add the color bar, the title, and the labels for the horizontal and vertical axis
color_bar = fig1.colorbar(mesh, ax=ax1, label="EOF Magnitude") # Color bar
ax1.set_title(f"EOF {i+1} Heatmap for Runoff (Variance Explained: {var_exp:.2f}%)",fontsize=12.5,) # Title
ax1.set_xlabel("Longitude") # Horizontal axis label
ax1.set_ylabel("Latitude") # Vertical axis label

## Plot the PC time series as well:
fig2, ax2 = plt.subplots(figsize=(10.75, 6.25))
pc_c = pcs_ro_2[:,i]
# Obtain the time from the data 
time_vals = snow_depth["valid_time"].values
# Adjust it to show months rather than years
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y')) # Adjust the format to month, year
fig2.autofmt_xdate() # Use this to prevent overlapping or the dates being crowded
ax2.plot(time_vals,pc_c, color = "steelblue", linewidth= 1.25)
ax2.set_title(f"PC{i+1} time series for Runoff (without seasonality)")
ax2.set_xlabel("Time")
ax2.set_ylabel("Amplitude")
ax2.grid()

## Add the "rectangle"
ax2.axvspan(time_vals[775], time_vals[1025], color='goldenrod', alpha=0.25, label='Highlighted Window')

## Use the New EOFs PCs from above:

## Cartopy with Satellite image:
### Latitudes and longitudes
latitudes = total_precip["latitude"].values
longitudes = total_precip["longitude"].values

## EOFs, PCs, and the variance explained
## variable for title and eof 
i = 1
eof1 = eofs_sd_2[i] 

## Google's satellite image
topo_tiles = cimgt.GoogleTiles(style="satellite") # Use satellite image

## Create the figure and axes
fig1 = plt.figure(figsize=(12.75, 7.25)) # Figure
ax1 = fig1.add_subplot(1, 1, 1, projection=topo_tiles.crs) # (nrows, ncols, index, the projection we are using)
# We will use the topo_tiles from above and the crs (coordinate reference system associated with the image)


## Now, we will add the image to the axes
ax1.add_image(topo_tiles, 8) # The 8 is the levels, which refers to the detail in our image

## Let's adjust the limits of our plot using the max/min of latitudes and longitudes
min_lat = latitudes.min()
max_lat = latitudes.max()
min_long = longitudes.min()
max_long = longitudes.max()
Adjust_v = 5
ax1.set_extent([min_long - Adjust_v, max_long + Adjust_v, min_lat - Adjust_v, max_lat + Adjust_v,],crs=ct.crs.PlateCarree(),)

## Create the heatmap
mesh = ax1.pcolormesh(longitudes,latitudes,eof1, cmap="viridis", alpha=0.5,transform=ct.crs.PlateCarree(),) # Alpha controls the transparency

## Add map features, such as coastiles, borders, and a states
ax1.add_feature(ct.feature.COASTLINE, linewidth=1.0, edgecolor="black")
ax1.add_feature(ct.feature.BORDERS, linestyle=":", linewidth=0.5, edgecolor="black")
ax1.add_feature(ct.feature.STATES, edgecolor="black", linewidth=0.7)

## Add labels for the latitude and longitude gridlines 
ax1.gridlines(draw_labels=True, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")


## Add the color bar, the title, and the labels for the horizontal and vertical axis
color_bar = fig1.colorbar(mesh, ax=ax1, label="EOF Magnitude") # Color bar
ax1.set_title(f"EOF {i+1} Heatmap with Satellite Background for Snow Depth (without seasonality)",fontsize=12.5,) # Title
ax1.set_xlabel("Longitude") # Horizontal axis label
ax1.set_ylabel("Latitude") # Vertical axis label

## Plot the PC time series as well:
fig2, ax2 = plt.subplots(figsize=(10.75, 6.25))
pc_c = pcs_sd_2[:,i]
# Obtain the time from the data 
time_vals = snow_depth["valid_time"].values
# Adjust it to show months rather than years
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y')) # Adjust the format to month, year
fig2.autofmt_xdate() # Use this to prevent overlapping or the dates being crowded
ax2.plot(time_vals,pc_c, color = "steelblue", linewidth= 1.25)
ax2.set_title(f"PC{i+1} time series for Snow Depth (without seasonality)")
ax2.set_xlabel("Time")
ax2.set_ylabel("Amplitude")
ax2.grid()

## EOF 1 Snow Depth without seasonality and 1st mode removed

snow_d3 = snow_depth["sd"] # Temperature data
anomaly = snow_d3 - snow_d3.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
seasonality = anomaly.groupby("valid_time.dayofyear").mean("valid_time")
## Now take out seasonality from our anomaly
anomaly = anomaly.groupby("valid_time.dayofyear") - seasonality

## Conver to a numpy array for the SVD
anomaly = anomaly.values

## Create Data Matrix
n_time, n_lat, n_lon = anomaly.shape # Obtain the dimensions
X_sd_3 = anomaly.reshape(n_time, n_lat * n_lon)

## Reduced SVD
U_sd_3, S_sd_3, Vt_sd_3 = np.linalg.svd(X_sd_3, full_matrices=False)

## Now Remove the First Mode from our data 

# Calculate the first mode
first_mode_sd_3 = (U_sd_3[:, 0:1] * S_sd_3[0]) @ Vt_sd_3[0:1, :]

# Subtract the first mode from our data 
X_sd_3_filt = X_sd_3 - first_mode_sd_3 

# Re-run the SVD again for our filtered data 
U_sd_3_f, S_sd_3_f, Vt_sd_3_f = np.linalg.svd(X_sd_3_filt, full_matrices=False)


## Reshape EOF modes and PCs
eofs_sd_3_f = Vt_sd_3_f.reshape(-1, n_lat, n_lon) # Make it as we had before we created the data matrix
pcs_sd_3_f = U_sd_3_f * S_sd_3_f # Principal components
variance_explained_sd_3_f = (S_sd_3_f**2) / np.sum(S_sd_3_f**2) # Varience explained

## Use the New EOFs PCs from above:

## Cartopy with Satellite image:
### Latitudes and longitudes
latitudes = total_precip["latitude"].values
longitudes = total_precip["longitude"].values

## EOFs, PCs, and the variance explained
## variable for title and eof 
i = 0
eof1 = eofs_sd_3_f[i] 

## Google's satellite image
topo_tiles = cimgt.GoogleTiles(style="satellite") # Use satellite image

## Create the figure and axes
fig1 = plt.figure(figsize=(12.75, 7.25)) # Figure
ax1 = fig1.add_subplot(1, 1, 1, projection=topo_tiles.crs) # (nrows, ncols, index, the projection we are using)
# We will use the topo_tiles from above and the crs (coordinate reference system associated with the image)


## Now, we will add the image to the axes
ax1.add_image(topo_tiles, 8) # The 8 is the levels, which refers to the detail in our image

## Let's adjust the limits of our plot using the max/min of latitudes and longitudes
min_lat = latitudes.min()
max_lat = latitudes.max()
min_long = longitudes.min()
max_long = longitudes.max()
Adjust_v = 5
ax1.set_extent([min_long - Adjust_v, max_long + Adjust_v, min_lat - Adjust_v, max_lat + Adjust_v,],crs=ct.crs.PlateCarree(),)

## Create the heatmap
mesh = ax1.pcolormesh(longitudes,latitudes,eof1, cmap="viridis", alpha=0.5,transform=ct.crs.PlateCarree(),) # Alpha controls the transparency

## Add map features, such as coastiles, borders, and a states
ax1.add_feature(ct.feature.COASTLINE, linewidth=1.0, edgecolor="black")
ax1.add_feature(ct.feature.BORDERS, linestyle=":", linewidth=0.5, edgecolor="black")
ax1.add_feature(ct.feature.STATES, edgecolor="black", linewidth=0.7)

## Add labels for the latitude and longitude gridlines 
ax1.gridlines(draw_labels=True, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")


## Add the color bar, the title, and the labels for the horizontal and vertical axis
color_bar = fig1.colorbar(mesh, ax=ax1, label="EOF Magnitude") # Color bar
ax1.set_title(f"EOF {i+1} Heatmap with Satellite Background for Snow Depth (without seasonality & 1st mode)",fontsize=12.5,) # Title
ax1.set_xlabel("Longitude") # Horizontal axis label
ax1.set_ylabel("Latitude") # Vertical axis label

## Plot the PC time series as well:
fig2, ax2 = plt.subplots(figsize=(10.75, 6.25))
pc_c = pcs_sd_3_f[:,i]
# Obtain the time from the data 
time_vals = snow_depth["valid_time"].values
# Adjust it to show months rather than years
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y')) # Adjust the format to month, year
fig2.autofmt_xdate() # Use this to prevent overlapping or the dates being crowded
ax2.plot(time_vals,pc_c, color = "steelblue", linewidth= 1.25)
ax2.set_title(f"PC{i+1} time series for Snow Depth (without seasonality & 1st mode)")
ax2.set_xlabel("Time")
ax2.set_ylabel("Amplitude")
ax2.grid()

## Now let's discuss the projection:

## Implement the reduced SVD in python to do a EOF on total precipitation

total_p = total_precip["tp"] # Temperature data
anomaly = total_p - total_p.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
seasonality = anomaly.groupby("valid_time.dayofyear").mean("valid_time")
## Now take out seasonality from our anomaly
anomaly = anomaly.groupby("valid_time.dayofyear") - seasonality

## Conver to a numpy array for the SVD
anomaly = anomaly.values

## Create Data Matrix
n_time, n_lat, n_lon = anomaly.shape # Obtain the dimensions
X_tp = anomaly.reshape(n_time, n_lat * n_lon)

## Reduced SVD
U_tp, S_tp, Vt_tp = np.linalg.svd(X_tp, full_matrices=False)

## Reshape EOF modes and PCs
eofs_tot_precip = Vt_tp.reshape(-1, n_lat, n_lon) # Make it as we had before we created the data matrix
pcs_tot_precip = U_tp * S_tp # Principal components
variance_explained_tot_precip = (S_tp**2) / np.sum(S_tp**2) # Varience explained

## Now let's implement it for the Snow Depth data 

snow_d = snow_depth["sd"] # Snow depth data
anomaly = snow_d - snow_d.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
seasonality = anomaly.groupby("valid_time.dayofyear").mean("valid_time")
## Now take out seasonality from our anomaly
anomaly = anomaly.groupby("valid_time.dayofyear") - seasonality

## Conver to a numpy array for the SVD
anomaly = anomaly.values

## Create Data Matrix
n_time, n_lat, n_lon = anomaly.shape # Obtain the dimensions
X_sd = anomaly.reshape(n_time, n_lat * n_lon)

## Reduced SVD
U_sd, S_sd, Vt_sd = np.linalg.svd(X_sd, full_matrices=False)

## Reshape EOF modes and PCs
eofs_snow_d = Vt_sd.reshape(-1, n_lat, n_lon) # Make it as we had before we created the data matrix
pcs_snow_d = U_sd * S_sd # Principal components
variance_explained_snow_d = (S_sd**2) / np.sum(S_sd**2) # Varience explained

## Now, let's implement it for the Temperature data

temp = temperatures["t2m"] # Snow depth data
anomaly = temp - temp.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
seasonality = anomaly.groupby("valid_time.dayofyear").mean("valid_time")
## Now take out seasonality from our anomaly
anomaly = anomaly.groupby("valid_time.dayofyear") - seasonality

## Conver to a numpy array for the SVD
anomaly = anomaly.values

## Create Data Matrix
n_time, n_lat, n_lon = anomaly.shape # Obtain the dimensions
X_temp = anomaly.reshape(n_time, n_lat * n_lon)

## Reduced SVD
U_temp, S_temp, Vt_temp = np.linalg.svd(X_temp, full_matrices=False)

## Reshape EOF modes and PCs
eofs_temp = Vt_temp.reshape(-1, n_lat, n_lon) # Make it as we had before we created the data matrix
pcs_temp = U_temp * S_temp # Principal components
variance_explained_temp = (S_temp**2) / np.sum(S_temp**2) # Varience explained

## Now, let's implement it for the Snow Melt data 

snow_m = snow_melt["smlt"] # Snow depth data
anomaly = snow_m - snow_m.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
seasonality = anomaly.groupby("valid_time.dayofyear").mean("valid_time")
## Now take out seasonality from our anomaly
anomaly = anomaly.groupby("valid_time.dayofyear") - seasonality

## Conver to a numpy array for the SVD
anomaly = anomaly.values

## Create Data Matrix
n_time, n_lat, n_lon = anomaly.shape # Obtain the dimensions
X_sm = anomaly.reshape(n_time, n_lat * n_lon)

## Reduced SVD
U_sm, S_sm, Vt_sm = np.linalg.svd(X_sm, full_matrices=False)

## Reshape EOF modes and PCs
eofs_snow_m = Vt_sm.reshape(-1, n_lat, n_lon) # Make it as we had before we created the data matrix
pcs_snow_m = U_sm * S_sm # Principal components
variance_explained_snow_m = (S_sm**2) / np.sum(S_sm**2) # Varience explained


## Now let's implement it for Snow Rate data 

snow_r = snow_rate["avg_tsrwe"] # Snow depth data
anomaly = snow_r - snow_r.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
seasonality = anomaly.groupby("valid_time.dayofyear").mean("valid_time")
## Now take out seasonality from our anomaly
anomaly = anomaly.groupby("valid_time.dayofyear") - seasonality

## Conver to a numpy array for the SVD
anomaly = anomaly.values

## Create Data Matrix
n_time, n_lat, n_lon = anomaly.shape # Obtain the dimensions
X_sr = anomaly.reshape(n_time, n_lat * n_lon)

## Reduced SVD
U_sr, S_sr, Vt_sr = np.linalg.svd(X_sr, full_matrices=False)

## Reshape EOF modes and PCs
eofs_snow_r = Vt_sr.reshape(-1, n_lat, n_lon) # Make it as we had before we created the data matrix
pcs_snow_r = U_sr * S_sr # Principal components
variance_explained_snow_r = (S_sr**2) / np.sum(S_sr**2) # Varience explained


## Now let's implement it for the Run off data 

run_o = run_off["avg_rorwe"] # Snow depth data
anomaly = run_o - run_o.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
seasonality = anomaly.groupby("valid_time.dayofyear").mean("valid_time")
## Now take out seasonality from our anomaly
anomaly = anomaly.groupby("valid_time.dayofyear") - seasonality

## Conver to a numpy array for the SVD
anomaly = anomaly.values

## Create Data Matrix
n_time, n_lat, n_lon = anomaly.shape # Obtain the dimensions
X_ro = anomaly.reshape(n_time, n_lat * n_lon)

## Reduced SVD
U_ro, S_ro, Vt_ro = np.linalg.svd(X_ro, full_matrices=False)

## Reshape EOF modes and PCs
eofs_run_off = Vt_ro.reshape(-1, n_lat, n_lon) # Make it as we had before we created the data matrix
pcs_run_off = U_ro * S_ro # Principal components
variance_explained_run_off = (S_ro**2) / np.sum(S_ro**2) # Varience explained

## Projection Method 

### First Attempt
# Target is total precipitation and predictor is snow depth

# Calculate the lambdas
lambdas_m = S_tp**2 # Total precipitation 

# Now, calculate the dot product 
dot_product = X_sd.T @ pcs_tot_precip # @ is used for the dot product and make sure to tranpose the first one to match the shapes

# Now calculate the 
varphi = dot_product/lambdas_m

# At last, we will now reshape it to have the correct dimensions 
eofs_projection_tp_sd = varphi.T.reshape(-1,n_lat, n_lon)

## Second attempt, let's now switch them around
# Target is snow depth and the predictor is total precipitation

# Calculate the lambdas
lambdas_m = S_sd**2 # Total precipitation 

# Now, calculate the dot product 
dot_product = X_tp.T @ pcs_snow_d # @ is used for the dot product and make sure to tranpose the first one to match the shapes

# Now calculate the 
varphi = dot_product/lambdas_m

# At last, we will now reshape it to have the correct dimensions 
eofs_projection_sd_tp = varphi.T.reshape(-1,n_lat, n_lon)

## Third attempt, let's now make temperatures the predictor and snow depth the target

# Calculate the lambdas
lambdas_m = S_sd**2 # Total precipitation 

# Now, calculate the dot product 
dot_product = X_temp.T @ pcs_snow_d # @ is used for the dot product and make sure to tranpose the first one to match the shapes

# Now calculate the 
varphi = dot_product/lambdas_m

# At last, we will now reshape it to have the correct dimensions 
eofs_projection_sd_temp = varphi.T.reshape(-1,n_lat, n_lon)

## Fourth attempt, let's now make snow depth the predictor and temperature the target

# Calculate the lambdas
lambdas_m = S_temp**2 # Total precipitation 

# Now, calculate the dot product 
dot_product = X_sd.T @ pcs_temp # @ is used for the dot product and make sure to tranpose the first one to match the shapes

# Now calculate the 
varphi = dot_product/lambdas_m

# At last, we will now reshape it to have the correct dimensions 
eofs_projection_temp_sd = varphi.T.reshape(-1,n_lat, n_lon)

## 5th attempt, lets use the rest of the data (Snow Melt as predictor, and Temperature as target)

# Calculate the lambdas
lambdas_m = S_temp**2 # Target's Sigma Matrix containing the lambdas

# Now, calculate the dot product 
dot_product = X_sm.T @ pcs_snow_m # @ is used for the dot product and make sure to tranpose the first one to match the shapes

# Now calculate the 
varphi = dot_product/lambdas_m

# At last, we will now reshape it to have the correct dimensions 
eofs_projection_temp_sm = varphi.T.reshape(-1,n_lat, n_lon)

## 6th attempt, (Temperature as a predictor and Snow Melt as a target)

# Calculate the lambdas
lambdas_m = S_sm**2 # Target's Sigma Matrix containing the lambdas

# Now, calculate the dot product 
dot_product = X_temp.T @ pcs_temp # @ is used for the dot product and make sure to tranpose the first one to match the shapes

# Now calculate the 
varphi = dot_product/lambdas_m

# At last, we will now reshape it to have the correct dimensions 
eofs_projection_sm_temp = varphi.T.reshape(-1,n_lat, n_lon)

## 7th attempt, (Run_off as predictor and Temperature as target)

# Calculate the lambdas
lambdas_m = S_temp**2 # Target's Sigma Matrix containing the lambdas

# Now, calculate the dot product 
dot_product = X_ro.T @ pcs_run_off # @ is used for the dot product and make sure to tranpose the first one to match the shapes

# Now calculate the 
varphi = dot_product/lambdas_m

# At last, we will now reshape it to have the correct dimensions 
eofs_projection_temp_ro = varphi.T.reshape(-1,n_lat, n_lon)

## 8th attempt, (Temperature as predictor and Run_off as target)

# Calculate the lambdas
lambdas_m = S_ro**2 # Target's Sigma Matrix containing the lambdas

# Now, calculate the dot product 
dot_product = X_temp.T @ pcs_temp # @ is used for the dot product and make sure to tranpose the first one to match the shapes

# Now calculate the 
varphi = dot_product/lambdas_m

# At last, we will now reshape it to have the correct dimensions 
eofs_projection_ro_temp = varphi.T.reshape(-1,n_lat, n_lon)

## 9th attempt, (Run_off as predictor, Total precipitation as a target)

# Calculate the lambdas
lambdas_m = S_tp**2 # Target's Sigma Matrix containing the lambdas

# Now, calculate the dot product 
dot_product = X_ro.T @ pcs_run_off # @ is used for the dot product and make sure to tranpose the first one to match the shapes

# Now calculate the 
varphi = dot_product/lambdas_m

# At last, we will now reshape it to have the correct dimensions 
eofs_projection_tp_ro = varphi.T.reshape(-1,n_lat, n_lon)

## 10th attempt, (Total precipitation as predictor, Run_off as target)

# Calculate the lambdas
lambdas_m = S_ro**2 # Target's Sigma Matrix containing the lambdas

# Now, calculate the dot product 
dot_product = X_tp.T @ pcs_tot_precip # @ is used for the dot product and make sure to tranpose the first one to match the shapes

# Now calculate the 
varphi = dot_product/lambdas_m

# At last, we will now reshape it to have the correct dimensions 
eofs_projection_ro_tp = varphi.T.reshape(-1,n_lat, n_lon)

## Check 5th - 10th attemp (the dot product is wrong)

## 11th attempt, (Total precipitation as predictor, Snow_melt as target)

# Calculate the lambdas
lambdas_m = S_sm**2 # Target's Sigma Matrix containing the lambdas

# Now, calculate the dot product 
dot_product = X_tp.T @ pcs_snow_m # @ is used for the dot product and make sure to tranpose the first one to match the shapes

# Now calculate the 
varphi = dot_product/lambdas_m

# At last, we will now reshape it to have the correct dimensions 
eofs_projection_sm_tp = varphi.T.reshape(-1,n_lat, n_lon)

## 12th attempt, (Temperature as predictor, Snow_melt as target)

# Calculate the lambdas
lambdas_m = S_sm**2 # Target's Sigma Matrix containing the lambdas

# Now, calculate the dot product 
dot_product = X_temp.T @ pcs_snow_m # @ is used for the dot product and make sure to tranpose the first one to match the shapes

# Now calculate the 
varphi = dot_product/lambdas_m

# At last, we will now reshape it to have the correct dimensions 
eofs_projection_sm_temp = varphi.T.reshape(-1,n_lat, n_lon)

## 13 attempt (Total precipitation as predictor, Snow_rate  as target)

# Calculate the lambdas
lambdas_m = S_sr**2 # Target's Sigma Matrix containing the lambdas

# Now, calculate the dot product 
dot_product = X_tp.T @ pcs_snow_r # @ is used for the dot product and make sure to tranpose the first one to match the shapes

# Now calculate the 
varphi = dot_product/lambdas_m

# At last, we will now reshape it to have the correct dimensions 
eofs_projection_sr_tp = varphi.T.reshape(-1,n_lat, n_lon)

## 14 attempt (Temperature as predictor, Snow_rate as target)

# Calculate the lambdas
lambdas_m = S_sr**2 # Target's Sigma Matrix containing the lambdas

# Now, calculate the dot product 
dot_product = X_temp.T @ pcs_snow_r # @ is used for the dot product and make sure to tranpose the first one to match the shapes

# Now calculate the 
varphi = dot_product/lambdas_m

# At last, we will now reshape it to have the correct dimensions 
eofs_projection_sr_temp = varphi.T.reshape(-1,n_lat, n_lon)

# Plot the new eofs:

## Use the New EOFs PCs from above:

## Cartopy with Satellite image:
### Latitudes and longitudes
latitudes = total_precip["latitude"].values
longitudes = total_precip["longitude"].values

## EOFs, PCs, and the variance explained
## variable for title and eof 
i = 0
eof1 = eofs_projection_sm_tp[i] 

## Google's satellite image
topo_tiles = cimgt.GoogleTiles(style="satellite") # Use satellite image

## Create the figure and axes
fig1 = plt.figure(figsize=(12.75, 7.25)) # Figure
ax1 = fig1.add_subplot(1, 1, 1, projection=topo_tiles.crs) # (nrows, ncols, index, the projection we are using)
# We will use the topo_tiles from above and the crs (coordinate reference system associated with the image)


## Now, we will add the image to the axes
ax1.add_image(topo_tiles, 8) # The 8 is the levels, which refers to the detail in our image

## Let's adjust the limits of our plot using the max/min of latitudes and longitudes
min_lat = latitudes.min()
max_lat = latitudes.max()
min_long = longitudes.min()
max_long = longitudes.max()
Adjust_v = 5
ax1.set_extent([min_long - Adjust_v, max_long + Adjust_v, min_lat - Adjust_v, max_lat + Adjust_v,],crs=ct.crs.PlateCarree(),)

## Create the heatmap
mesh = ax1.pcolormesh(longitudes,latitudes,eof1, cmap="viridis", alpha=0.5,transform=ct.crs.PlateCarree(),) # Alpha controls the transparency

## Add map features, such as coastiles, borders, and a states
ax1.add_feature(ct.feature.COASTLINE, linewidth=1.0, edgecolor="black")
ax1.add_feature(ct.feature.BORDERS, linestyle=":", linewidth=0.5, edgecolor="black")
ax1.add_feature(ct.feature.STATES, edgecolor="black", linewidth=0.7)

## Add labels for the latitude and longitude gridlines 
ax1.gridlines(draw_labels=True, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")


## Add the color bar, the title, and the labels for the horizontal and vertical axis
color_bar = fig1.colorbar(mesh, ax=ax1, label="EOF Magnitude") # Color bar
ax1.set_title(f"EOF {i+1} Projection (Snow Melt as target, and Total precipitation as predictor)",fontsize=12.5,) # Title
ax1.set_xlabel("Longitude") # Horizontal axis label
ax1.set_ylabel("Latitude") # Vertical axis label

## Plot the PC time series as well:
fig2, ax2 = plt.subplots(figsize=(10.75, 6.25))
pc_c = pcs_snow_m[:,i]
# Obtain the time from the data 
time_vals = snow_depth["valid_time"].values
# Adjust it to show months rather than years
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y')) # Adjust the format to month, year
fig2.autofmt_xdate() # Use this to prevent overlapping or the dates being crowded
ax2.plot(time_vals,pc_c, color = "steelblue", linewidth= 1.25)
ax2.set_title(f"PC{i+1} time series for Snow Melt (without seasonality)")
ax2.set_xlabel("Time")
ax2.set_ylabel("Amplitude")
ax2.grid()

# Plot the new eofs:

## Use the New EOFs PCs from above:

## Cartopy with Satellite image:
### Latitudes and longitudes
latitudes = total_precip["latitude"].values
longitudes = total_precip["longitude"].values

## EOFs, PCs, and the variance explained
## variable for title and eof 
i = 0
eof1 = eofs_projection_sm_temp[i] 

## Google's satellite image
topo_tiles = cimgt.GoogleTiles(style="satellite") # Use satellite image

## Create the figure and axes
fig1 = plt.figure(figsize=(12.75, 7.25)) # Figure
ax1 = fig1.add_subplot(1, 1, 1, projection=topo_tiles.crs) # (nrows, ncols, index, the projection we are using)
# We will use the topo_tiles from above and the crs (coordinate reference system associated with the image)


## Now, we will add the image to the axes
ax1.add_image(topo_tiles, 8) # The 8 is the levels, which refers to the detail in our image

## Let's adjust the limits of our plot using the max/min of latitudes and longitudes
min_lat = latitudes.min()
max_lat = latitudes.max()
min_long = longitudes.min()
max_long = longitudes.max()
Adjust_v = 5
ax1.set_extent([min_long - Adjust_v, max_long + Adjust_v, min_lat - Adjust_v, max_lat + Adjust_v,],crs=ct.crs.PlateCarree(),)

## Create the heatmap
mesh = ax1.pcolormesh(longitudes,latitudes,eof1, cmap="viridis", alpha=0.5,transform=ct.crs.PlateCarree(),) # Alpha controls the transparency

## Add map features, such as coastiles, borders, and a states
ax1.add_feature(ct.feature.COASTLINE, linewidth=1.0, edgecolor="black")
ax1.add_feature(ct.feature.BORDERS, linestyle=":", linewidth=0.5, edgecolor="black")
ax1.add_feature(ct.feature.STATES, edgecolor="black", linewidth=0.7)

## Add labels for the latitude and longitude gridlines 
ax1.gridlines(draw_labels=True, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")


## Add the color bar, the title, and the labels for the horizontal and vertical axis
color_bar = fig1.colorbar(mesh, ax=ax1, label="EOF Magnitude") # Color bar
ax1.set_title(f"EOF {i+1} Projection (Snow Melt as target, and Temperature as predictor)",fontsize=12.5,) # Title
ax1.set_xlabel("Longitude") # Horizontal axis label
ax1.set_ylabel("Latitude") # Vertical axis label

## Plot the PC time series as well:
fig2, ax2 = plt.subplots(figsize=(10.75, 6.25))
pc_c = pcs_snow_m[:,i]
# Obtain the time from the data 
time_vals = snow_depth["valid_time"].values
# Adjust it to show months rather than years
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y')) # Adjust the format to month, year
fig2.autofmt_xdate() # Use this to prevent overlapping or the dates being crowded
ax2.plot(time_vals,pc_c, color = "steelblue", linewidth= 1.25)
ax2.set_title(f"PC{i+1} time series for Snow Melt (without seasonality)")
ax2.set_xlabel("Time")
ax2.set_ylabel("Amplitude")
ax2.grid()

# Plot the new eofs:

## Use the New EOFs PCs from above:

## Cartopy with Satellite image:
### Latitudes and longitudes
latitudes = total_precip["latitude"].values
longitudes = total_precip["longitude"].values

## EOFs, PCs, and the variance explained
## variable for title and eof 
i = 0
eof1 = eofs_projection_sr_tp[i] 

## Google's satellite image
topo_tiles = cimgt.GoogleTiles(style="satellite") # Use satellite image

## Create the figure and axes
fig1 = plt.figure(figsize=(12.75, 7.25)) # Figure
ax1 = fig1.add_subplot(1, 1, 1, projection=topo_tiles.crs) # (nrows, ncols, index, the projection we are using)
# We will use the topo_tiles from above and the crs (coordinate reference system associated with the image)


## Now, we will add the image to the axes
ax1.add_image(topo_tiles, 8) # The 8 is the levels, which refers to the detail in our image

## Let's adjust the limits of our plot using the max/min of latitudes and longitudes
min_lat = latitudes.min()
max_lat = latitudes.max()
min_long = longitudes.min()
max_long = longitudes.max()
Adjust_v = 5
ax1.set_extent([min_long - Adjust_v, max_long + Adjust_v, min_lat - Adjust_v, max_lat + Adjust_v,],crs=ct.crs.PlateCarree(),)

## Create the heatmap
mesh = ax1.pcolormesh(longitudes,latitudes,eof1, cmap="viridis", alpha=0.5,transform=ct.crs.PlateCarree(),) # Alpha controls the transparency

## Add map features, such as coastiles, borders, and a states
ax1.add_feature(ct.feature.COASTLINE, linewidth=1.0, edgecolor="black")
ax1.add_feature(ct.feature.BORDERS, linestyle=":", linewidth=0.5, edgecolor="black")
ax1.add_feature(ct.feature.STATES, edgecolor="black", linewidth=0.7)

## Add labels for the latitude and longitude gridlines 
ax1.gridlines(draw_labels=True, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")


## Add the color bar, the title, and the labels for the horizontal and vertical axis
color_bar = fig1.colorbar(mesh, ax=ax1, label="EOF Magnitude") # Color bar
ax1.set_title(f"EOF {i+1} Projection (Snow Rate as target, and Total precipitation as predictor)",fontsize=12.5,) # Title
ax1.set_xlabel("Longitude") # Horizontal axis label
ax1.set_ylabel("Latitude") # Vertical axis label

## Plot the PC time series as well:
fig2, ax2 = plt.subplots(figsize=(10.75, 6.25))
pc_c = pcs_snow_r[:,i]
# Obtain the time from the data 
time_vals = snow_depth["valid_time"].values
# Adjust it to show months rather than years
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y')) # Adjust the format to month, year
fig2.autofmt_xdate() # Use this to prevent overlapping or the dates being crowded
ax2.plot(time_vals,pc_c, color = "steelblue", linewidth= 1.25)
ax2.set_title(f"PC{i+1} time series for Snow Rate (without seasonality)")
ax2.set_xlabel("Time")
ax2.set_ylabel("Amplitude")
ax2.grid()

# Plot the new eofs:

## Use the New EOFs PCs from above:

## Cartopy with Satellite image:
### Latitudes and longitudes
latitudes = total_precip["latitude"].values
longitudes = total_precip["longitude"].values

## EOFs, PCs, and the variance explained
## variable for title and eof 
i = 0
eof1 = eofs_projection_sr_temp[i] 

## Google's satellite image
topo_tiles = cimgt.GoogleTiles(style="satellite") # Use satellite image

## Create the figure and axes
fig1 = plt.figure(figsize=(12.75, 7.25)) # Figure
ax1 = fig1.add_subplot(1, 1, 1, projection=topo_tiles.crs) # (nrows, ncols, index, the projection we are using)
# We will use the topo_tiles from above and the crs (coordinate reference system associated with the image)


## Now, we will add the image to the axes
ax1.add_image(topo_tiles, 8) # The 8 is the levels, which refers to the detail in our image

## Let's adjust the limits of our plot using the max/min of latitudes and longitudes
min_lat = latitudes.min()
max_lat = latitudes.max()
min_long = longitudes.min()
max_long = longitudes.max()
Adjust_v = 5
ax1.set_extent([min_long - Adjust_v, max_long + Adjust_v, min_lat - Adjust_v, max_lat + Adjust_v,],crs=ct.crs.PlateCarree(),)

## Create the heatmap
mesh = ax1.pcolormesh(longitudes,latitudes,eof1, cmap="viridis", alpha=0.5,transform=ct.crs.PlateCarree(),) # Alpha controls the transparency

## Add map features, such as coastiles, borders, and a states
ax1.add_feature(ct.feature.COASTLINE, linewidth=1.0, edgecolor="black")
ax1.add_feature(ct.feature.BORDERS, linestyle=":", linewidth=0.5, edgecolor="black")
ax1.add_feature(ct.feature.STATES, edgecolor="black", linewidth=0.7)

## Add labels for the latitude and longitude gridlines 
ax1.gridlines(draw_labels=True, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")


## Add the color bar, the title, and the labels for the horizontal and vertical axis
color_bar = fig1.colorbar(mesh, ax=ax1, label="EOF Magnitude") # Color bar
ax1.set_title(f"EOF {i+1} Projection (Snow Rate as target, and Temperature as predictor)",fontsize=12.5,) # Title
ax1.set_xlabel("Longitude") # Horizontal axis label
ax1.set_ylabel("Latitude") # Vertical axis label

## Plot the PC time series as well:
fig2, ax2 = plt.subplots(figsize=(10.75, 6.25))
pc_c = pcs_snow_r[:,i]
# Obtain the time from the data 
time_vals = snow_depth["valid_time"].values
# Adjust it to show months rather than years
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y')) # Adjust the format to month, year
fig2.autofmt_xdate() # Use this to prevent overlapping or the dates being crowded
ax2.plot(time_vals,pc_c, color = "steelblue", linewidth= 1.25)
ax2.set_title(f"PC{i+1} time series for Snow Melt (without seasonality)")
ax2.set_xlabel("Time")
ax2.set_ylabel("Amplitude")
ax2.grid()

# Plot the new eofs:

## Use the New EOFs PCs from above:

## Cartopy with Satellite image:
### Latitudes and longitudes
latitudes = total_precip["latitude"].values
longitudes = total_precip["longitude"].values

## EOFs, PCs, and the variance explained
## variable for title and eof 
i = 0
eof1 = eofs_temp[i] 

## Google's satellite image
topo_tiles = cimgt.GoogleTiles(style="satellite") # Use satellite image

## Create the figure and axes
fig1 = plt.figure(figsize=(12.75, 7.25)) # Figure
ax1 = fig1.add_subplot(1, 1, 1, projection=topo_tiles.crs) # (nrows, ncols, index, the projection we are using)
# We will use the topo_tiles from above and the crs (coordinate reference system associated with the image)


## Now, we will add the image to the axes
ax1.add_image(topo_tiles, 8) # The 8 is the levels, which refers to the detail in our image

## Let's adjust the limits of our plot using the max/min of latitudes and longitudes
min_lat = latitudes.min()
max_lat = latitudes.max()
min_long = longitudes.min()
max_long = longitudes.max()
Adjust_v = 5
ax1.set_extent([min_long - Adjust_v, max_long + Adjust_v, min_lat - Adjust_v, max_lat + Adjust_v,],crs=ct.crs.PlateCarree(),)

## Create the heatmap
mesh = ax1.pcolormesh(longitudes,latitudes,eof1, cmap="viridis", alpha=0.5,transform=ct.crs.PlateCarree(),) # Alpha controls the transparency

## Add map features, such as coastiles, borders, and a states
ax1.add_feature(ct.feature.COASTLINE, linewidth=1.0, edgecolor="black")
ax1.add_feature(ct.feature.BORDERS, linestyle=":", linewidth=0.5, edgecolor="black")
ax1.add_feature(ct.feature.STATES, edgecolor="black", linewidth=0.7)

## Add labels for the latitude and longitude gridlines 
ax1.gridlines(draw_labels=True, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")


## Add the color bar, the title, and the labels for the horizontal and vertical axis
color_bar = fig1.colorbar(mesh, ax=ax1, label="EOF Magnitude") # Color bar
ax1.set_title(f"EOF {i+1} Projection (Snow Rate as target, and Temperature as predictor)",fontsize=12.5,) # Title
ax1.set_xlabel("Longitude") # Horizontal axis label
ax1.set_ylabel("Latitude") # Vertical axis label

## Plot the PC time series as well:
fig2, ax2 = plt.subplots(figsize=(10.75, 6.25))
pc_c = pcs_temp[:,i]
# Obtain the time from the data 
time_vals = temperatures["valid_time"].values
# Adjust it to show months rather than years
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y')) # Adjust the format to month, year
fig2.autofmt_xdate() # Use this to prevent overlapping or the dates being crowded
ax2.plot(time_vals,pc_c, color = "steelblue", linewidth= 1.25)
ax2.set_title(f"PC{i+1} time series for Temperature (without seasonality)")
ax2.set_xlabel("Time")
ax2.set_ylabel("Amplitude")
ax2.grid()

########## Working with Lake Mead Water Levels

## Group by month (or year if necessary)
lake_mead["datetime"] = pd.to_datetime(lake_mead["datetime"])
lake_mead.set_index("datetime", inplace=True)

# Grouping by month
Lake_Mead_M = lake_mead["pool elevation"].resample("MS").mean()
# Grouping by year
Lake_Mead_Y = lake_mead["pool elevation"].resample("YS").mean()

## Create the plot
fig, ax = plt.subplots(figsize=(12.75,5.25))
ax.plot(Lake_Mead_M.index, Lake_Mead_M.values, color = "steelblue", linewidth = 1.25)
ax.set_xlabel("Time (Grouping by Months) ")
ax.set_ylabel("Water Level")
ax.grid()
ax.set_title("Lake Mead Water Level Time Series")
# plt.savefig('Nina4_timeseries_jccs.png', dpi=250)

## Create the plot
fig, ax = plt.subplots(figsize=(12.75,5.25))
ax.plot(Lake_Mead_Y.index, Lake_Mead_Y.values, color = "steelblue", linewidth = 1.25)
ax.set_xlabel("Time (Grouping by Years) ")
ax.set_ylabel("Water Level")
ax.grid()
ax.set_title("Lake Mead Water Level Time Series")
# plt.savefig('Nina4_timeseries_jccs.png', dpi=250)

##### Working with Projections

# Plot the new eofs:

## Use the New EOFs PCs from above:

## Cartopy with Satellite image:
### Latitudes and longitudes
latitudes = total_precip["latitude"].values
longitudes = total_precip["longitude"].values

## EOFs, PCs, and the variance explained
## variable for title and eof 
i = 0
eof1 = eofs_projection_temp_sd[i] 

## Google's satellite image
topo_tiles = cimgt.GoogleTiles(style="satellite") # Use satellite image

## Create the figure and axes
fig1 = plt.figure(figsize=(12.75, 7.25)) # Figure
ax1 = fig1.add_subplot(1, 1, 1, projection=topo_tiles.crs) # (nrows, ncols, index, the projection we are using)
# We will use the topo_tiles from above and the crs (coordinate reference system associated with the image)


## Now, we will add the image to the axes
ax1.add_image(topo_tiles, 8) # The 8 is the levels, which refers to the detail in our image

## Let's adjust the limits of our plot using the max/min of latitudes and longitudes
min_lat = latitudes.min()
max_lat = latitudes.max()
min_long = longitudes.min()
max_long = longitudes.max()
Adjust_v = 5
ax1.set_extent([min_long - Adjust_v, max_long + Adjust_v, min_lat - Adjust_v, max_lat + Adjust_v,],crs=ct.crs.PlateCarree(),)

## Create the heatmap
mesh = ax1.pcolormesh(longitudes,latitudes,eof1, cmap="viridis", alpha=0.5,transform=ct.crs.PlateCarree(),) # Alpha controls the transparency

## Add map features, such as coastiles, borders, and a states
ax1.add_feature(ct.feature.COASTLINE, linewidth=1.0, edgecolor="black")
ax1.add_feature(ct.feature.BORDERS, linestyle=":", linewidth=0.5, edgecolor="black")
ax1.add_feature(ct.feature.STATES, edgecolor="black", linewidth=0.7)

## Add labels for the latitude and longitude gridlines 
ax1.gridlines(draw_labels=True, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")


## Add the color bar, the title, and the labels for the horizontal and vertical axis
color_bar = fig1.colorbar(mesh, ax=ax1, label="EOF Magnitude") # Color bar
ax1.set_title(f"EOF {i+1} Projection (Temperature as target, and Snow Depth as predictor)",fontsize=12.5,) # Title
ax1.set_xlabel("Longitude") # Horizontal axis label
ax1.set_ylabel("Latitude") # Vertical axis label

## Plot the PC time series as well:
fig2, ax2 = plt.subplots(figsize=(10.75, 6.25))
pc_c = pcs_snow_d[:,i]
# Obtain the time from the data 
time_vals = snow_d["valid_time"].values
# Adjust it to show months rather than years
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y')) # Adjust the format to month, year
fig2.autofmt_xdate() # Use this to prevent overlapping or the dates being crowded
ax2.plot(time_vals,pc_c, color = "steelblue", linewidth= 1.25)
ax2.set_title(f"PC{i+1} time series for Snow Depth (without seasonality)")
ax2.set_xlabel("Time")
ax2.set_ylabel("Amplitude")
ax2.grid()

# Plot the new eofs:

## Use the New EOFs PCs from above:

## Cartopy with Satellite image:
### Latitudes and longitudes
latitudes = total_precip["latitude"].values
longitudes = total_precip["longitude"].values

## EOFs, PCs, and the variance explained
## variable for title and eof 
i = 0
eof1 = eofs_projection_tp_sd[i] 

## Google's satellite image
topo_tiles = cimgt.GoogleTiles(style="satellite") # Use satellite image

## Create the figure and axes
fig1 = plt.figure(figsize=(12.75, 7.25)) # Figure
ax1 = fig1.add_subplot(1, 1, 1, projection=topo_tiles.crs) # (nrows, ncols, index, the projection we are using)
# We will use the topo_tiles from above and the crs (coordinate reference system associated with the image)


## Now, we will add the image to the axes
ax1.add_image(topo_tiles, 8) # The 8 is the levels, which refers to the detail in our image

## Let's adjust the limits of our plot using the max/min of latitudes and longitudes
min_lat = latitudes.min()
max_lat = latitudes.max()
min_long = longitudes.min()
max_long = longitudes.max()
Adjust_v = 5
ax1.set_extent([min_long - Adjust_v, max_long + Adjust_v, min_lat - Adjust_v, max_lat + Adjust_v,],crs=ct.crs.PlateCarree(),)

## Create the heatmap
mesh = ax1.pcolormesh(longitudes,latitudes,eof1, cmap="viridis", alpha=0.5,transform=ct.crs.PlateCarree(),) # Alpha controls the transparency

## Add map features, such as coastiles, borders, and a states
ax1.add_feature(ct.feature.COASTLINE, linewidth=1.0, edgecolor="black")
ax1.add_feature(ct.feature.BORDERS, linestyle=":", linewidth=0.5, edgecolor="black")
ax1.add_feature(ct.feature.STATES, edgecolor="black", linewidth=0.7)

## Add labels for the latitude and longitude gridlines 
ax1.gridlines(draw_labels=True, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")


## Add the color bar, the title, and the labels for the horizontal and vertical axis
color_bar = fig1.colorbar(mesh, ax=ax1, label="EOF Magnitude") # Color bar
ax1.set_title(f"EOF {i+1} Projection (Total Precipitation as target, and Snow Depth as predictor)",fontsize=12.5,) # Title
ax1.set_xlabel("Longitude") # Horizontal axis label
ax1.set_ylabel("Latitude") # Vertical axis label

## Plot the PC time series as well:
fig2, ax2 = plt.subplots(figsize=(10.75, 6.25))
pc_c = pcs_snow_d[:,i]
# Obtain the time from the data 
time_vals = snow_d["valid_time"].values
# Adjust it to show months rather than years
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y')) # Adjust the format to month, year
fig2.autofmt_xdate() # Use this to prevent overlapping or the dates being crowded
ax2.plot(time_vals,pc_c, color = "steelblue", linewidth= 1.25)
ax2.set_title(f"PC{i+1} time series for Snow Depth (without seasonality)")
ax2.set_xlabel("Time")
ax2.set_ylabel("Amplitude")
ax2.grid()

## Calculate New Projections 

# Target is total precipitation and predictor is snow depth

# Calculate the lambdas
lambdas_m = S_tp**2 # Total precipitation 

# Now, calculate the dot product 
dot_product = X_sd_3_filt.T @ pcs_tot_precip # @ is used for the dot product and make sure to tranpose the first one to match the shapes

# Now calculate the 
varphi = dot_product/lambdas_m

# At last, we will now reshape it to have the correct dimensions 
eofs_projection_tp_sd_f1 = varphi.T.reshape(-1,n_lat, n_lon)

## Second attempt, let's now switch them around
# Target is snow depth and the predictor is total precipitation

# Calculate the lambdas
lambdas_m = S_temp**2 # Total precipitation 

# Now, calculate the dot product 
dot_product = X_sd_3_filt.T @ pcs_temp # @ is used for the dot product and make sure to tranpose the first one to match the shapes

# Now calculate the 
varphi = dot_product/lambdas_m

# At last, we will now reshape it to have the correct dimensions 
eofs_projection_temp_sd_f1 = varphi.T.reshape(-1,n_lat, n_lon)

# Plot the new eofs:

## Cartopy with Satellite image:
### Latitudes and longitudes
latitudes = total_precip["latitude"].values
longitudes = total_precip["longitude"].values

## EOFs, PCs, and the variance explained
## variable for title and eof 
i = 0
eof1 = eofs_projection_temp_sd_f1[i] 

## Google's satellite image
topo_tiles = cimgt.GoogleTiles(style="satellite") # Use satellite image

## Create the figure and axes
fig1 = plt.figure(figsize=(12.75, 7.25)) # Figure
ax1 = fig1.add_subplot(1, 1, 1, projection=topo_tiles.crs) # (nrows, ncols, index, the projection we are using)
# We will use the topo_tiles from above and the crs (coordinate reference system associated with the image)


## Now, we will add the image to the axes
ax1.add_image(topo_tiles, 8) # The 8 is the levels, which refers to the detail in our image

## Let's adjust the limits of our plot using the max/min of latitudes and longitudes
min_lat = latitudes.min()
max_lat = latitudes.max()
min_long = longitudes.min()
max_long = longitudes.max()
Adjust_v = 5
ax1.set_extent([min_long - Adjust_v, max_long + Adjust_v, min_lat - Adjust_v, max_lat + Adjust_v,],crs=ct.crs.PlateCarree(),)

## Create the heatmap
mesh = ax1.pcolormesh(longitudes,latitudes,eof1, cmap="viridis", alpha=0.5,transform=ct.crs.PlateCarree(),) # Alpha controls the transparency

## Add map features, such as coastiles, borders, and a states
ax1.add_feature(ct.feature.COASTLINE, linewidth=1.0, edgecolor="black")
ax1.add_feature(ct.feature.BORDERS, linestyle=":", linewidth=0.5, edgecolor="black")
ax1.add_feature(ct.feature.STATES, edgecolor="black", linewidth=0.7)

## Add labels for the latitude and longitude gridlines 
ax1.gridlines(draw_labels=True, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")


## Add the color bar, the title, and the labels for the horizontal and vertical axis
color_bar = fig1.colorbar(mesh, ax=ax1, label="EOF Magnitude") # Color bar
ax1.set_title(f"EOF {i+1} Projection (Temperature as target, and Snow Depth as predictor (1st Mode Removed)",fontsize=12.5,) # Title
ax1.set_xlabel("Longitude") # Horizontal axis label
ax1.set_ylabel("Latitude") # Vertical axis label

## Plot the PC time series as well:
fig2, ax2 = plt.subplots(figsize=(10.75, 6.25))
pc_c = pcs_sd_3_f[:,i]
# Obtain the time from the data 
time_vals = snow_d["valid_time"].values
# Adjust it to show months rather than years
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y')) # Adjust the format to month, year
fig2.autofmt_xdate() # Use this to prevent overlapping or the dates being crowded
ax2.plot(time_vals,pc_c, color = "steelblue", linewidth= 1.25)
ax2.set_title(f"PC{i+1} time series for Snow Depth (without seasonality and first mode)")
ax2.set_xlabel("Time")
ax2.set_ylabel("Amplitude")
ax2.grid()

# Plot the new eofs:

## Cartopy with Satellite image:
### Latitudes and longitudes
latitudes = total_precip["latitude"].values
longitudes = total_precip["longitude"].values

## EOFs, PCs, and the variance explained
## variable for title and eof 
i = 1
eof1 = eofs_projection_temp_sd_f1[i] 

## Google's satellite image
topo_tiles = cimgt.GoogleTiles(style="satellite") # Use satellite image

## Create the figure and axes
fig1 = plt.figure(figsize=(12.75, 7.25)) # Figure
ax1 = fig1.add_subplot(1, 1, 1, projection=topo_tiles.crs) # (nrows, ncols, index, the projection we are using)
# We will use the topo_tiles from above and the crs (coordinate reference system associated with the image)


## Now, we will add the image to the axes
ax1.add_image(topo_tiles, 8) # The 8 is the levels, which refers to the detail in our image

## Let's adjust the limits of our plot using the max/min of latitudes and longitudes
min_lat = latitudes.min()
max_lat = latitudes.max()
min_long = longitudes.min()
max_long = longitudes.max()
Adjust_v = 5
ax1.set_extent([min_long - Adjust_v, max_long + Adjust_v, min_lat - Adjust_v, max_lat + Adjust_v,],crs=ct.crs.PlateCarree(),)

## Create the heatmap
mesh = ax1.pcolormesh(longitudes,latitudes,eof1, cmap="viridis", alpha=0.5,transform=ct.crs.PlateCarree(),) # Alpha controls the transparency

## Add map features, such as coastiles, borders, and a states
ax1.add_feature(ct.feature.COASTLINE, linewidth=1.0, edgecolor="black")
ax1.add_feature(ct.feature.BORDERS, linestyle=":", linewidth=0.5, edgecolor="black")
ax1.add_feature(ct.feature.STATES, edgecolor="black", linewidth=0.7)

## Add labels for the latitude and longitude gridlines 
ax1.gridlines(draw_labels=True, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")


## Add the color bar, the title, and the labels for the horizontal and vertical axis
color_bar = fig1.colorbar(mesh, ax=ax1, label="EOF Magnitude") # Color bar
ax1.set_title(f"EOF {i+1} Projection (Temperature as target, and Snow Depth as predictor (1st Mode Removed)",fontsize=12.5,) # Title
ax1.set_xlabel("Longitude") # Horizontal axis label
ax1.set_ylabel("Latitude") # Vertical axis label

## Plot the PC time series as well:
fig2, ax2 = plt.subplots(figsize=(10.75, 6.25))
pc_c = pcs_sd_3_f[:,i]
# Obtain the time from the data 
time_vals = snow_d["valid_time"].values
# Adjust it to show months rather than years
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y')) # Adjust the format to month, year
fig2.autofmt_xdate() # Use this to prevent overlapping or the dates being crowded
ax2.plot(time_vals,pc_c, color = "steelblue", linewidth= 1.25)
ax2.set_title(f"PC{i+1} time series for Snow Depth (without seasonality and first mode)")
ax2.set_xlabel("Time")
ax2.set_ylabel("Amplitude")
ax2.grid()

## Snow Rate as Predictor of Total Precipitation (Without First Mode)
# Plot the new eofs:

## Cartopy with Satellite image:
### Latitudes and longitudes
latitudes = total_precip["latitude"].values
longitudes = total_precip["longitude"].values

## EOFs, PCs, and the variance explained
## variable for title and eof 
i = 0
eof1 = eofs_projection_tp_sd_f1[i] 

## Google's satellite image
topo_tiles = cimgt.GoogleTiles(style="satellite") # Use satellite image

## Create the figure and axes
fig1 = plt.figure(figsize=(12.75, 7.25)) # Figure
ax1 = fig1.add_subplot(1, 1, 1, projection=topo_tiles.crs) # (nrows, ncols, index, the projection we are using)
# We will use the topo_tiles from above and the crs (coordinate reference system associated with the image)


## Now, we will add the image to the axes
ax1.add_image(topo_tiles, 8) # The 8 is the levels, which refers to the detail in our image

## Let's adjust the limits of our plot using the max/min of latitudes and longitudes
min_lat = latitudes.min()
max_lat = latitudes.max()
min_long = longitudes.min()
max_long = longitudes.max()
Adjust_v = 5
ax1.set_extent([min_long - Adjust_v, max_long + Adjust_v, min_lat - Adjust_v, max_lat + Adjust_v,],crs=ct.crs.PlateCarree(),)

## Create the heatmap
mesh = ax1.pcolormesh(longitudes,latitudes,eof1, cmap="viridis", alpha=0.5,transform=ct.crs.PlateCarree(),) # Alpha controls the transparency

## Add map features, such as coastiles, borders, and a states
ax1.add_feature(ct.feature.COASTLINE, linewidth=1.0, edgecolor="black")
ax1.add_feature(ct.feature.BORDERS, linestyle=":", linewidth=0.5, edgecolor="black")
ax1.add_feature(ct.feature.STATES, edgecolor="black", linewidth=0.7)

## Add labels for the latitude and longitude gridlines 
ax1.gridlines(draw_labels=True, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")


## Add the color bar, the title, and the labels for the horizontal and vertical axis
color_bar = fig1.colorbar(mesh, ax=ax1, label="EOF Magnitude") # Color bar
ax1.set_title(f"EOF {i+1} Projection (Total Precipitation as target, and Snow Depth as predictor (1st Mode Removed)",fontsize=12.5,) # Title
ax1.set_xlabel("Longitude") # Horizontal axis label
ax1.set_ylabel("Latitude") # Vertical axis label

## Plot the PC time series as well:
fig2, ax2 = plt.subplots(figsize=(10.75, 6.25))
pc_c = pcs_sd_3_f[:,i]
# Obtain the time from the data 
time_vals = snow_d["valid_time"].values
# Adjust it to show months rather than years
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y')) # Adjust the format to month, year
fig2.autofmt_xdate() # Use this to prevent overlapping or the dates being crowded
ax2.plot(time_vals,pc_c, color = "steelblue", linewidth= 1.25)
ax2.set_title(f"PC{i+1} time series for Snow Depth (without seasonality and first mode)")
ax2.set_xlabel("Time")
ax2.set_ylabel("Amplitude")
ax2.grid()

# Plot the new eofs:

## Cartopy with Satellite image:
### Latitudes and longitudes
latitudes = total_precip["latitude"].values
longitudes = total_precip["longitude"].values

## EOFs, PCs, and the variance explained
## variable for title and eof 
i = 1
eof1 = eofs_projection_tp_sd_f1[i] 

## Google's satellite image
topo_tiles = cimgt.GoogleTiles(style="satellite") # Use satellite image

## Create the figure and axes
fig1 = plt.figure(figsize=(12.75, 7.25)) # Figure
ax1 = fig1.add_subplot(1, 1, 1, projection=topo_tiles.crs) # (nrows, ncols, index, the projection we are using)
# We will use the topo_tiles from above and the crs (coordinate reference system associated with the image)


## Now, we will add the image to the axes
ax1.add_image(topo_tiles, 8) # The 8 is the levels, which refers to the detail in our image

## Let's adjust the limits of our plot using the max/min of latitudes and longitudes
min_lat = latitudes.min()
max_lat = latitudes.max()
min_long = longitudes.min()
max_long = longitudes.max()
Adjust_v = 5
ax1.set_extent([min_long - Adjust_v, max_long + Adjust_v, min_lat - Adjust_v, max_lat + Adjust_v,],crs=ct.crs.PlateCarree(),)

## Create the heatmap
mesh = ax1.pcolormesh(longitudes,latitudes,eof1, cmap="viridis", alpha=0.5,transform=ct.crs.PlateCarree(),) # Alpha controls the transparency

## Add map features, such as coastiles, borders, and a states
ax1.add_feature(ct.feature.COASTLINE, linewidth=1.0, edgecolor="black")
ax1.add_feature(ct.feature.BORDERS, linestyle=":", linewidth=0.5, edgecolor="black")
ax1.add_feature(ct.feature.STATES, edgecolor="black", linewidth=0.7)

## Add labels for the latitude and longitude gridlines 
ax1.gridlines(draw_labels=True, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")


## Add the color bar, the title, and the labels for the horizontal and vertical axis
color_bar = fig1.colorbar(mesh, ax=ax1, label="EOF Magnitude") # Color bar
ax1.set_title(f"EOF {i+1} Projection (Total Precipitation as target, and Snow Depth as predictor (1st Mode Removed)",fontsize=12.5,) # Title
ax1.set_xlabel("Longitude") # Horizontal axis label
ax1.set_ylabel("Latitude") # Vertical axis label

## Plot the PC time series as well:
fig2, ax2 = plt.subplots(figsize=(10.75, 6.25))
pc_c = pcs_sd_3_f[:,i]
# Obtain the time from the data 
time_vals = snow_d["valid_time"].values
# Adjust it to show months rather than years
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y')) # Adjust the format to month, year
fig2.autofmt_xdate() # Use this to prevent overlapping or the dates being crowded
ax2.plot(time_vals,pc_c, color = "steelblue", linewidth= 1.25)
ax2.set_title(f"PC{i+1} time series for Snow Depth (without seasonality and first mode)")
ax2.set_xlabel("Time")
ax2.set_ylabel("Amplitude")
ax2.grid()

############## Extreme Values Analysis 

## Considering very high and low values for the temperature and total precipitation in regards to snow depth 

## Calculate the spational average temperature for each day
daily_mean_temp = temperatures['t2m'].mean(dim=['latitude', 'longitude'])
## Do the same for total precipitation 
daily_mean_tp = total_precip['tp'].mean(dim=['latitude', 'longitude'])

# Threshold values 
tp_upper_v = daily_mean_tp.quantile(0.90, dim="valid_time")
tp_lower_v = daily_mean_tp.quantile(0.10, dim="valid_time")
temp_upper_v = daily_mean_temp.quantile(0.90, dim="valid_time")
temp_lower_v = daily_mean_temp.quantile(0.10, dim="valid_time")

## Filtering by these thresholds


# Total Precipitation 

# Upper Extreme 
tp_upper_vals = daily_mean_tp >= tp_upper_v 
tp_extreme_vals_upper = total_precip.sel(valid_time=tp_upper_vals)

# Lower Extreme 
tp_lower_vals = daily_mean_tp <= tp_lower_v 
tp_extreme_vals_lower = total_precip.sel(valid_time=tp_lower_vals)

# Temperature

# Upper Extreme 
temp_upper_vals = daily_mean_temp >= temp_upper_v 
temp_extreme_vals_upper = temperatures.sel(valid_time=temp_upper_vals)

# Lower Extreme 
temp_lower_vals = daily_mean_temp <= temp_lower_v 
temp_extreme_vals_lower = temperatures.sel(valid_time=temp_lower_vals)

## Now, we will follow the usual SVD process with these filtered data subsets of extreme values. Consider:

# Total Precipitation

# Extreme Upper Values

tp_ex_up = tp_extreme_vals_upper['tp']  # Current Data Set
anomaly =  tp_ex_up - tp_ex_up.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
seasonality = total_precip["tp"].groupby("valid_time.dayofyear").mean("valid_time")
## Now take out seasonality from our anomaly
anomaly = anomaly.groupby("valid_time.dayofyear") - seasonality

## Conver to a numpy array for the SVD
anomaly = anomaly.values

## Create Data Matrix
n_time, n_lat, n_lon = anomaly.shape # Obtain the dimensions
X_tp_ex_up = anomaly.reshape(n_time, n_lat * n_lon)

## Reduced SVD
U_tp_ex_up, S_tp_ex_up, Vt_tp_ex_up = np.linalg.svd(X_tp_ex_up, full_matrices=False)

## Reshape EOF modes and PCs
eofs_tp_ex_up = Vt_tp_ex_up.reshape(-1, n_lat, n_lon) # Make it as we had before we created the data matrix
pcs_tp_ex_up = U_tp_ex_up * S_tp_ex_up # Principal components
variance_explained_tp_ex_up = (S_tp_ex_up**2) / np.sum(S_tp_ex_up**2) # Varience explained

# Extreme Lower Values 

tp_ex_lw = tp_extreme_vals_lower['tp']  # Current Data Set
anomaly =  tp_ex_lw - tp_ex_lw.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
seasonality = total_precip["tp"].groupby("valid_time.dayofyear").mean("valid_time")
## Now take out seasonality from our anomaly
anomaly = anomaly.groupby("valid_time.dayofyear") - seasonality

## Conver to a numpy array for the SVD
anomaly = anomaly.values

## Create Data Matrix
n_time, n_lat, n_lon = anomaly.shape # Obtain the dimensions
X_tp_ex_lw = anomaly.reshape(n_time, n_lat * n_lon)

## Reduced SVD
U_tp_ex_lw, S_tp_ex_lw, Vt_tp_ex_lw = np.linalg.svd(X_tp_ex_lw, full_matrices=False)

## Reshape EOF modes and PCs
eofs_tp_ex_lw = Vt_tp_ex_lw.reshape(-1, n_lat, n_lon) # Make it as we had before we created the data matrix
pcs_tp_ex_lw = U_tp_ex_lw * S_tp_ex_lw # Principal components
variance_explained_tp_ex_lw = (S_tp_ex_lw**2) / np.sum(S_tp_ex_lw**2) # Varience explained

# Temperatures

# Extreme Upper Values

temp_ex_up = temp_extreme_vals_upper['t2m']  # Current Data Set
anomaly =  temp_ex_up - temp_ex_up.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
seasonality = temperatures["t2m"].groupby("valid_time.dayofyear").mean("valid_time")
## Now take out seasonality from our anomaly
anomaly = anomaly.groupby("valid_time.dayofyear") - seasonality

## Conver to a numpy array for the SVD
anomaly = anomaly.values

## Create Data Matrix
n_time, n_lat, n_lon = anomaly.shape # Obtain the dimensions
X_temp_ex_up = anomaly.reshape(n_time, n_lat * n_lon)

## Reduced SVD
U_temp_ex_up, S_temp_ex_up, Vt_temp_ex_up = np.linalg.svd(X_temp_ex_up, full_matrices=False)

## Reshape EOF modes and PCs
eofs_temp_ex_up = Vt_temp_ex_up.reshape(-1, n_lat, n_lon) # Make it as we had before we created the data matrix
pcs_temp_ex_up = U_temp_ex_up * S_temp_ex_up # Principal components
variance_explained_temp_ex_up = (S_temp_ex_up**2) / np.sum(S_temp_ex_up**2) # Varience explained

# Extreme Lower Values 

temp_ex_lw = temp_extreme_vals_lower['t2m']  # Current Data Set
anomaly =  temp_ex_lw - temp_ex_lw.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
seasonality = temperatures["t2m"].groupby("valid_time.dayofyear").mean("valid_time")
## Now take out seasonality from our anomaly
anomaly = anomaly.groupby("valid_time.dayofyear") - seasonality

## Conver to a numpy array for the SVD
anomaly = anomaly.values

## Create Data Matrix
n_time, n_lat, n_lon = anomaly.shape # Obtain the dimensions
X_temp_ex_lw = anomaly.reshape(n_time, n_lat * n_lon)

## Reduced SVD
U_temp_ex_lw, S_temp_ex_lw, Vt_temp_ex_lw = np.linalg.svd(X_temp_ex_lw, full_matrices=False)

## Reshape EOF modes and PCs
eofs_temp_ex_lw = Vt_temp_ex_lw.reshape(-1, n_lat, n_lon) # Make it as we had before we created the data matrix
pcs_temp_ex_lw = U_temp_ex_lw * S_temp_ex_lw # Principal components
variance_explained_temp_ex_lw = (S_temp_ex_lw**2) / np.sum(S_temp_ex_lw**2) # Varience explained

## Create the Plots of the EOFs from above:

## Total Precipitation High Extreme Values

## Cartopy with Satellite image:
### Latitudes and longitudes
latitudes = total_precip["latitude"].values
longitudes = total_precip["longitude"].values

## EOFs, PCs, and the variance explained
## variable for title and eof 
i = 0
eof1 = eofs_tp_ex_up[i] 

## Google's satellite image
topo_tiles = cimgt.GoogleTiles(style="satellite") # Use satellite image

## Create the figure and axes
fig1 = plt.figure(figsize=(12.75, 7.25)) # Figure
ax1 = fig1.add_subplot(1, 1, 1, projection=topo_tiles.crs) # (nrows, ncols, index, the projection we are using)
# We will use the topo_tiles from above and the crs (coordinate reference system associated with the image)


## Now, we will add the image to the axes
ax1.add_image(topo_tiles, 8) # The 8 is the levels, which refers to the detail in our image

## Let's adjust the limits of our plot using the max/min of latitudes and longitudes
min_lat = latitudes.min()
max_lat = latitudes.max()
min_long = longitudes.min()
max_long = longitudes.max()
Adjust_v = 5
ax1.set_extent([min_long - Adjust_v, max_long + Adjust_v, min_lat - Adjust_v, max_lat + Adjust_v,],crs=ct.crs.PlateCarree(),)

## Create the heatmap
mesh = ax1.pcolormesh(longitudes,latitudes,eof1, cmap="viridis", alpha=0.5,transform=ct.crs.PlateCarree(),) # Alpha controls the transparency

## Add map features, such as coastiles, borders, and a states
ax1.add_feature(ct.feature.COASTLINE, linewidth=1.0, edgecolor="black")
ax1.add_feature(ct.feature.BORDERS, linestyle=":", linewidth=0.5, edgecolor="black")
ax1.add_feature(ct.feature.STATES, edgecolor="black", linewidth=0.7)

## Add labels for the latitude and longitude gridlines 
ax1.gridlines(draw_labels=True, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")


## Add the color bar, the title, and the labels for the horizontal and vertical axis
color_bar = fig1.colorbar(mesh, ax=ax1, label="EOF Magnitude") # Color bar
ax1.set_title(f"EOF {i+1} Total Precipitation (High Exteme Values), Variance Explained = {round(variance_explained_tp_ex_up[0]*100,2)}%",fontsize=12.5,) # Title
ax1.set_xlabel("Longitude") # Horizontal axis label
ax1.set_ylabel("Latitude") # Vertical axis label

## Plot the PC time series as well:
fig2, ax2 = plt.subplots(figsize=(10.75, 6.25))
pc_c = pcs_tp_ex_up[:,i]
# Obtain the time from the data 
time_vals = tp_ex_up["valid_time"].values
# Adjust it to show months rather than years
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y')) # Adjust the format to month, year
fig2.autofmt_xdate() # Use this to prevent overlapping or the dates being crowded
ax2.plot(time_vals,pc_c, color = "steelblue", linewidth= 1.25)
ax2.set_title(f"PC{i+1} time series for Total Precipitation (High Extreme Values)")
ax2.set_xlabel("Time")
ax2.set_ylabel("Amplitude")
ax2.grid()

## Total Precipitation High Extreme Values

## Cartopy with Satellite image:
### Latitudes and longitudes
latitudes = total_precip["latitude"].values
longitudes = total_precip["longitude"].values

## EOFs, PCs, and the variance explained
## variable for title and eof 
i = 0
eof1 = eofs_tp_ex_lw[i] 

## Google's satellite image
topo_tiles = cimgt.GoogleTiles(style="satellite") # Use satellite image

## Create the figure and axes
fig1 = plt.figure(figsize=(12.75, 7.25)) # Figure
ax1 = fig1.add_subplot(1, 1, 1, projection=topo_tiles.crs) # (nrows, ncols, index, the projection we are using)
# We will use the topo_tiles from above and the crs (coordinate reference system associated with the image)


## Now, we will add the image to the axes
ax1.add_image(topo_tiles, 8) # The 8 is the levels, which refers to the detail in our image

## Let's adjust the limits of our plot using the max/min of latitudes and longitudes
min_lat = latitudes.min()
max_lat = latitudes.max()
min_long = longitudes.min()
max_long = longitudes.max()
Adjust_v = 5
ax1.set_extent([min_long - Adjust_v, max_long + Adjust_v, min_lat - Adjust_v, max_lat + Adjust_v,],crs=ct.crs.PlateCarree(),)

## Create the heatmap
mesh = ax1.pcolormesh(longitudes,latitudes,eof1, cmap="viridis", alpha=0.5,transform=ct.crs.PlateCarree(),) # Alpha controls the transparency

## Add map features, such as coastiles, borders, and a states
ax1.add_feature(ct.feature.COASTLINE, linewidth=1.0, edgecolor="black")
ax1.add_feature(ct.feature.BORDERS, linestyle=":", linewidth=0.5, edgecolor="black")
ax1.add_feature(ct.feature.STATES, edgecolor="black", linewidth=0.7)

## Add labels for the latitude and longitude gridlines 
ax1.gridlines(draw_labels=True, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")


## Add the color bar, the title, and the labels for the horizontal and vertical axis
color_bar = fig1.colorbar(mesh, ax=ax1, label="EOF Magnitude") # Color bar
ax1.set_title(f"EOF {i+1} Total Precipitation (Low Exteme Values), Variance Explained = {round(variance_explained_tp_ex_lw[0]*100,2)}%",fontsize=12.5,) # Title
ax1.set_xlabel("Longitude") # Horizontal axis label
ax1.set_ylabel("Latitude") # Vertical axis label

## Plot the PC time series as well:
fig2, ax2 = plt.subplots(figsize=(10.75, 6.25))
pc_c = pcs_tp_ex_lw[:,i]
# Obtain the time from the data 
time_vals = tp_ex_lw["valid_time"].values
# Adjust it to show months rather than years
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y')) # Adjust the format to month, year
fig2.autofmt_xdate() # Use this to prevent overlapping or the dates being crowded
ax2.plot(time_vals,pc_c, color = "steelblue", linewidth= 1.25)
ax2.set_title(f"PC{i+1} time series for Total Precipitation (Low Extreme Values)")
ax2.set_xlabel("Time")
ax2.set_ylabel("Amplitude")
ax2.grid()

## Create the Plots of the EOFs from above:

## Total Precipitation High Extreme Values

## Cartopy with Satellite image:
### Latitudes and longitudes
latitudes = total_precip["latitude"].values
longitudes = total_precip["longitude"].values

## EOFs, PCs, and the variance explained
## variable for title and eof 
i = 1
eof1 = eofs_temp_ex_up[i] 

## Google's satellite image
topo_tiles = cimgt.GoogleTiles(style="satellite") # Use satellite image

## Create the figure and axes
fig1 = plt.figure(figsize=(12.75, 7.25)) # Figure
ax1 = fig1.add_subplot(1, 1, 1, projection=topo_tiles.crs) # (nrows, ncols, index, the projection we are using)
# We will use the topo_tiles from above and the crs (coordinate reference system associated with the image)


## Now, we will add the image to the axes
ax1.add_image(topo_tiles, 8) # The 8 is the levels, which refers to the detail in our image

## Let's adjust the limits of our plot using the max/min of latitudes and longitudes
min_lat = latitudes.min()
max_lat = latitudes.max()
min_long = longitudes.min()
max_long = longitudes.max()
Adjust_v = 5
ax1.set_extent([min_long - Adjust_v, max_long + Adjust_v, min_lat - Adjust_v, max_lat + Adjust_v,],crs=ct.crs.PlateCarree(),)

## Create the heatmap
mesh = ax1.pcolormesh(longitudes,latitudes,eof1, cmap="viridis", alpha=0.5,transform=ct.crs.PlateCarree(),) # Alpha controls the transparency

## Add map features, such as coastiles, borders, and a states
ax1.add_feature(ct.feature.COASTLINE, linewidth=1.0, edgecolor="black")
ax1.add_feature(ct.feature.BORDERS, linestyle=":", linewidth=0.5, edgecolor="black")
ax1.add_feature(ct.feature.STATES, edgecolor="black", linewidth=0.7)

## Add labels for the latitude and longitude gridlines 
ax1.gridlines(draw_labels=True, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")


## Add the color bar, the title, and the labels for the horizontal and vertical axis
color_bar = fig1.colorbar(mesh, ax=ax1, label="EOF Magnitude") # Color bar
ax1.set_title(f"EOF {i+1} Temperatures (High Exteme Values), Variance Explained = {round(variance_explained_temp_ex_up[i]*100,2)}%",fontsize=12.5,) # Title
ax1.set_xlabel("Longitude") # Horizontal axis label
ax1.set_ylabel("Latitude") # Vertical axis label

## Plot the PC time series as well:
fig2, ax2 = plt.subplots(figsize=(10.75, 6.25))
pc_c = pcs_temp_ex_up[:,i]
# Obtain the time from the data 
time_vals = temp_ex_up["valid_time"].values
# Adjust it to show months rather than years
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y')) # Adjust the format to month, year
fig2.autofmt_xdate() # Use this to prevent overlapping or the dates being crowded
ax2.plot(time_vals,pc_c, color = "steelblue", linewidth= 1.25)
ax2.set_title(f"PC{i+1} time series for Temperatures (High Extreme Values)")
ax2.set_xlabel("Time")
ax2.set_ylabel("Amplitude")
ax2.grid()

## Create the Plots of the EOFs from above:

## Total Precipitation High Extreme Values

## Cartopy with Satellite image:
### Latitudes and longitudes
latitudes = total_precip["latitude"].values
longitudes = total_precip["longitude"].values

## EOFs, PCs, and the variance explained
## variable for title and eof 
i = 1
eof1 = eofs_temp_ex_lw[i] 

## Google's satellite image
topo_tiles = cimgt.GoogleTiles(style="satellite") # Use satellite image

## Create the figure and axes
fig1 = plt.figure(figsize=(12.75, 7.25)) # Figure
ax1 = fig1.add_subplot(1, 1, 1, projection=topo_tiles.crs) # (nrows, ncols, index, the projection we are using)
# We will use the topo_tiles from above and the crs (coordinate reference system associated with the image)


## Now, we will add the image to the axes
ax1.add_image(topo_tiles, 8) # The 8 is the levels, which refers to the detail in our image

## Let's adjust the limits of our plot using the max/min of latitudes and longitudes
min_lat = latitudes.min()
max_lat = latitudes.max()
min_long = longitudes.min()
max_long = longitudes.max()
Adjust_v = 5
ax1.set_extent([min_long - Adjust_v, max_long + Adjust_v, min_lat - Adjust_v, max_lat + Adjust_v,],crs=ct.crs.PlateCarree(),)

## Create the heatmap
mesh = ax1.pcolormesh(longitudes,latitudes,eof1, cmap="viridis", alpha=0.5,transform=ct.crs.PlateCarree(),) # Alpha controls the transparency

## Add map features, such as coastiles, borders, and a states
ax1.add_feature(ct.feature.COASTLINE, linewidth=1.0, edgecolor="black")
ax1.add_feature(ct.feature.BORDERS, linestyle=":", linewidth=0.5, edgecolor="black")
ax1.add_feature(ct.feature.STATES, edgecolor="black", linewidth=0.7)

## Add labels for the latitude and longitude gridlines 
ax1.gridlines(draw_labels=True, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")


## Add the color bar, the title, and the labels for the horizontal and vertical axis
color_bar = fig1.colorbar(mesh, ax=ax1, label="EOF Magnitude") # Color bar
ax1.set_title(f"EOF {i+1} Temperatures (Low Exteme Values), Variance Explained = {round(variance_explained_temp_ex_lw[0]*100,2)}%",fontsize=12.5,) # Title
ax1.set_xlabel("Longitude") # Horizontal axis label
ax1.set_ylabel("Latitude") # Vertical axis label

## Plot the PC time series as well:
fig2, ax2 = plt.subplots(figsize=(10.75, 6.25))
pc_c = pcs_temp_ex_lw[:,i]
# Obtain the time from the data 
time_vals = temp_ex_lw["valid_time"].values
# Adjust it to show months rather than years
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y')) # Adjust the format to month, year
fig2.autofmt_xdate() # Use this to prevent overlapping or the dates being crowded
ax2.plot(time_vals,pc_c, color = "steelblue", linewidth= 1.25)
ax2.set_title(f"PC{i+1} time series for Temperatures (Low Extreme Values)")
ax2.set_xlabel("Time")
ax2.set_ylabel("Amplitude")
ax2.grid()

## End of file