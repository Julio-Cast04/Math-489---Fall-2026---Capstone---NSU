#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec 07 00:29:53 2026

@author: juliocastillo-saldana04
"""

## Note: The code included in this file was used in a Jupiter Notebook file
## through Anaconda, if you wish to have the best possible experience or 
## avoid any possible issues, please transfer this code to a Jupiter Notebook
## file. Some libraries might need to be installed, and some data files will
## be needed to run the plots and certain parts of the code. If you encounter
## any errors try opening a Jupiter Notebook and running the code there, and make
## sure all files are in the same folder/directory as the current file.

# Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import xarray as xr
### Library for the coordinate plot
import cartopy as ct
import cartopy.io.img_tiles as cimgt
import matplotlib.dates as mdates

## Data 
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

# Filter/Slice all of our data to match Lake Mead's Time (We will update Lake Mead Later)
snow_depth_f = snow_depth.isel(valid_time=slice(0, 1865))
total_precip_f = total_precip.isel(valid_time=slice(0, 1865))
temperatures_f = temperatures.isel(valid_time=slice(0, 1865))
run_off_f = run_off.isel(valid_time=slice(0, 1865))
snow_melt_f = snow_melt.isel(valid_time=slice(0, 1865))
snow_rate_f = snow_rate.isel(valid_time=slice(0, 1865))

## First let's make the time interval shorter (filter it so that it matches the other data sets)
lake_mead_f = lake_mead.iloc[31380:33245] # Starting date, it ends on February 8th, 2026

time = pd.to_datetime(lake_mead_f["datetime"]) # create a time variable

# Plot of Lake Mead Water Levels

## Plot the PC time series as well:
fig2, ax2 = plt.subplots(figsize=(10.75, 6.25))
pc_c = lake_mead_f['pool elevation']
# Obtain the time from the data 
time_vals = snow_depth_f["valid_time"].values
# Adjust it to show months rather than years
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y')) # Adjust the format to month, year
fig2.autofmt_xdate() # Use this to prevent overlapping or the dates being crowded
ax2.plot(time_vals,pc_c, color = "steelblue", linewidth= 1.25)
ax2.set_title(f"Lake Mead Water Levels over the last few years")
ax2.set_xlabel("Time")
ax2.set_ylabel("Water Level above Sea Surface (in feet)")
ax2.grid()

## SVD Lake Mead

# Data and Mean Ensemble
water_level = lake_mead_f["pool elevation"]
dates = pd.to_datetime(lake_mead_f["datetime"])
anomaly = water_level - np.mean(water_level , axis = 0)
seasonality = anomaly.groupby(dates.dt.month).transform("mean")
anomaly_f = anomaly - seasonality

# Make it into a numpy array
anomaly_f = anomaly_f.to_numpy()

## Create Data Matrix
n_time = len(anomaly_f)
X_LM = anomaly_f.reshape(n_time, 1)

## SVD 
U_LM, S_LM, Vt_LM = np.linalg.svd(X_LM, full_matrices=False)

## PCs
pcs_lake_mead = U_LM * S_LM # Principal components
variance_explained_lake_mead = (S_LM**2) / np.sum(S_LM**2) # Varience explained

## Time Series

# Create time values:
t_vals = np.arange(0,1865, 1)
fig, ax = plt.subplots(figsize=(8.75, 10.25))
ax.plot(t_vals, pcs_lake_mead)

## SVDs
total_p = total_precip_f["tp"] # Temperature data
anomaly = total_p - total_p.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
# seasonality = anomaly.groupby("valid_time.dayofyear").mean("valid_time") # Use this for day of the year
seasonality = anomaly.groupby("valid_time.month").mean("valid_time")
## Now take out seasonality from our anomaly
anomaly = anomaly.groupby("valid_time.month") - seasonality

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

snow_d = snow_depth_f["sd"] # Snow depth data
anomaly = snow_d - snow_d.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
seasonality = anomaly.groupby("valid_time.month").mean("valid_time") 
## Now take out seasonality from our anomaly
anomaly = anomaly.groupby("valid_time.month") - seasonality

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

temp = temperatures_f["t2m"] # Snow depth data
anomaly = temp - temp.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
seasonality = anomaly.groupby("valid_time.month").mean("valid_time")
## Now take out seasonality from our anomaly
anomaly = anomaly.groupby("valid_time.month") - seasonality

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

snow_m = snow_melt_f["smlt"] # Snow depth data
anomaly = snow_m - snow_m.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
seasonality = anomaly.groupby("valid_time.month").mean("valid_time")
## Now take out seasonality from our anomaly
anomaly = anomaly.groupby("valid_time.month") - seasonality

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

snow_r = snow_rate_f["avg_tsrwe"] # Snow depth data
anomaly = snow_r - snow_r.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
seasonality = anomaly.groupby("valid_time.month").mean("valid_time")
## Now take out seasonality from our anomaly
anomaly = anomaly.groupby("valid_time.month") - seasonality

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

run_o = run_off_f["avg_rorwe"] # Snow depth data
anomaly = run_o - run_o.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
seasonality = anomaly.groupby("valid_time.month").mean("valid_time")
## Now take out seasonality from our anomaly
anomaly = anomaly.groupby("valid_time.month") - seasonality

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

## Projection

### 1st
# Target is Lake Mead and the Predictor is Snow Depth

# Calculate the lambdas
lambdas_m = S_LM**2 # Lake Mead

# Now, calculate the dot product 
dot_product = X_sd.T @ pcs_lake_mead # @ is used for the dot product and make sure to tranpose the first one to match the shapes

# Now calculate the 
varphi = dot_product/lambdas_m

# At last, we will now reshape it to have the correct dimensions 
eofs_projection_LM_sd = varphi.T.reshape(-1,n_lat, n_lon)

### 2nd
# Target is Lake Mead and the Predictor is Snow Melt

# Calculate the lambdas
lambdas_m = S_LM**2 # Lake Mead

# Now, calculate the dot product 
dot_product = X_sm.T @ pcs_lake_mead # @ is used for the dot product and make sure to tranpose the first one to match the shapes

# Now calculate the 
varphi = dot_product/lambdas_m

# At last, we will now reshape it to have the correct dimensions 
eofs_projection_LM_sm = varphi.T.reshape(-1,n_lat, n_lon)

### 3rd
# Target is Lake Mead and the Predictor is Snow Rate

# Calculate the lambdas
lambdas_m = S_LM**2 # Lake Mead

# Now, calculate the dot product 
dot_product = X_sr.T @ pcs_lake_mead # @ is used for the dot product and make sure to tranpose the first one to match the shapes

# Now calculate the 
varphi = dot_product/lambdas_m

# At last, we will now reshape it to have the correct dimensions 
eofs_projection_LM_sr = varphi.T.reshape(-1,n_lat, n_lon)

### 4th
# Target is Lake Mead and the Predictor is Total Precipitation

# Calculate the lambdas
lambdas_m = S_LM**2 # Lake Mead

# Now, calculate the dot product 
dot_product = X_tp.T @ pcs_lake_mead # @ is used for the dot product and make sure to tranpose the first one to match the shapes

# Now calculate the 
varphi = dot_product/lambdas_m

# At last, we will now reshape it to have the correct dimensions 
eofs_projection_LM_tp = varphi.T.reshape(-1,n_lat, n_lon)

### 5th
# Target is Lake Mead and the Predictor is Temperature

# Calculate the lambdas
lambdas_m = S_LM**2 # Lake Mead

# Now, calculate the dot product 
dot_product = X_temp.T @ pcs_lake_mead # @ is used for the dot product and make sure to tranpose the first one to match the shapes

# Now calculate the 
varphi = dot_product/lambdas_m

# At last, we will now reshape it to have the correct dimensions 
eofs_projection_LM_temp = varphi.T.reshape(-1,n_lat, n_lon)

### 6th
# Target is Lake Mead and the Predictor is Run Off

# Calculate the lambdas
lambdas_m = S_LM**2 # Lake Mead

# Now, calculate the dot product 
dot_product = X_ro.T @ pcs_lake_mead # @ is used for the dot product and make sure to tranpose the first one to match the shapes

# Now calculate the 
varphi = dot_product/lambdas_m

# At last, we will now reshape it to have the correct dimensions 
eofs_projection_LM_ro = varphi.T.reshape(-1,n_lat, n_lon)

## Cartopy with Satellite image:
### Latitudes and longitudes
latitudes = total_precip_f["latitude"].values
longitudes = total_precip_f["longitude"].values

## EOFs, PCs, and the variance explained
## variable for title and eof 
i = 0
eof1 = eofs_projection_LM_sd[i] 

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
ax1.set_title(f"EOF {i+1} Projection (Lake Mead as target, and Snow Depth as predictor)") # Title
ax1.set_xlabel("Longitude") # Horizontal axis label
ax1.set_ylabel("Latitude") # Vertical axis label

## Plot the PC time series as well:
fig2, ax2 = plt.subplots(figsize=(10.75, 6.25))
pc_c = pcs_lake_mead[:,i]
# Obtain the time from the data 
time_vals = snow_depth_f["valid_time"].values
# Adjust it to show months rather than years
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y')) # Adjust the format to month, year
fig2.autofmt_xdate() # Use this to prevent overlapping or the dates being crowded
ax2.plot(time_vals,pc_c, color = "steelblue", linewidth= 1.25)
ax2.set_title(f"PC{i+1} time series for Lake Mead (without seasonality (monthly grouping))")
ax2.set_xlabel("Time")
ax2.set_ylabel("Amplitude")
ax2.grid()

###### Without Seasonality 

## Data 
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

# Filter/Slice all of our data to match Lake Mead's Time (We will update Lake Mead Later)
snow_depth_f = snow_depth.isel(valid_time=slice(0, 1865))
total_precip_f = total_precip.isel(valid_time=slice(0, 1865))
temperatures_f = temperatures.isel(valid_time=slice(0, 1865))
run_off_f = run_off.isel(valid_time=slice(0, 1865))
snow_melt_f = snow_melt.isel(valid_time=slice(0, 1865))
snow_rate_f = snow_rate.isel(valid_time=slice(0, 1865))

## First let's make the time interval shorter (filter it so that it matches the other data sets)
lake_mead_f = lake_mead.iloc[31380:33245] # Starting date, it ends on February 8th, 2026

## SVD Lake Mead

# Data and Mean Ensemble
water_level = lake_mead_f["pool elevation"]
dates = pd.to_datetime(lake_mead_f["datetime"])
anomaly = water_level - np.mean(water_level , axis = 0)
seasonality = anomaly.groupby(dates.dt.month).transform("mean")
anomaly_f = anomaly - seasonality

# Make it into a numpy array
anomaly_f = anomaly_f.to_numpy()

## Create Data Matrix
n_time = len(anomaly_f)
X_LM = anomaly_f.reshape(n_time, 1)

## SVD 
U_LM, S_LM, Vt_LM = np.linalg.svd(X_LM, full_matrices=False)

## PCs
pcs_lake_mead = U_LM * S_LM # Principal components
variance_explained_lake_mead = (S_LM**2) / np.sum(S_LM**2) # Varience explained

## Time Series

# Create time values:
t_vals = np.arange(0,1865, 1)
fig, ax = plt.subplots(figsize=(8.75, 10.25))
ax.plot(t_vals, pcs_lake_mead)

## SVDs
total_p = total_precip_f["tp"] # Temperature data
anomaly = total_p - total_p.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
# seasonality = anomaly.groupby("valid_time.dayofyear").mean("valid_time") # Use this for day of the year
seasonality = anomaly.groupby("valid_time.month").mean("valid_time")
## Now take out seasonality from our anomaly
anomaly = anomaly.groupby("valid_time.month") - seasonality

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

snow_d = snow_depth_f["sd"] # Snow depth data
anomaly = snow_d - snow_d.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
seasonality = anomaly.groupby("valid_time.month").mean("valid_time")
## Now take out seasonality from our anomaly
anomaly = anomaly.groupby("valid_time.month") - seasonality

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

temp = temperatures_f["t2m"] # Snow depth data
anomaly = temp - temp.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
seasonality = anomaly.groupby("valid_time.month").mean("valid_time")
## Now take out seasonality from our anomaly
anomaly = anomaly.groupby("valid_time.month") - seasonality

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

snow_m = snow_melt_f["smlt"] # Snow depth data
anomaly = snow_m - snow_m.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
seasonality = anomaly.groupby("valid_time.month").mean("valid_time")
## Now take out seasonality from our anomaly
anomaly = anomaly.groupby("valid_time.month") - seasonality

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

snow_r = snow_rate_f["avg_tsrwe"] # Snow depth data
anomaly = snow_r - snow_r.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
seasonality = anomaly.groupby("valid_time.month").mean("valid_time")
## Now take out seasonality from our anomaly
anomaly = anomaly.groupby("valid_time.month") - seasonality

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

run_o = run_off_f["avg_rorwe"] # Snow depth data
anomaly = run_o - run_o.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
seasonality = anomaly.groupby("valid_time.month").mean("valid_time")
## Now take out seasonality from our anomaly
anomaly = anomaly.groupby("valid_time.month") - seasonality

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

## Projection

### 1st
# Target is Lake Mead and the Predictor is Snow Depth

# Calculate the lambdas
lambdas_m = S_LM**2 # Lake Mead

# Now, calculate the dot product 
dot_product = X_sd.T @ pcs_lake_mead # @ is used for the dot product and make sure to tranpose the first one to match the shapes

# Now calculate the 
varphi = dot_product/lambdas_m

# At last, we will now reshape it to have the correct dimensions 
eofs_projection_LM_sd = varphi.T.reshape(-1,n_lat, n_lon)

### 2nd
# Target is Lake Mead and the Predictor is Snow Melt

# Calculate the lambdas
lambdas_m = S_LM**2 # Lake Mead

# Now, calculate the dot product 
dot_product = X_sm.T @ pcs_lake_mead # @ is used for the dot product and make sure to tranpose the first one to match the shapes

# Now calculate the 
varphi = dot_product/lambdas_m

# At last, we will now reshape it to have the correct dimensions 
eofs_projection_LM_sm = varphi.T.reshape(-1,n_lat, n_lon)

### 3rd
# Target is Lake Mead and the Predictor is Snow Rate

# Calculate the lambdas
lambdas_m = S_LM**2 # Lake Mead

# Now, calculate the dot product 
dot_product = X_sr.T @ pcs_lake_mead # @ is used for the dot product and make sure to tranpose the first one to match the shapes

# Now calculate the 
varphi = dot_product/lambdas_m

# At last, we will now reshape it to have the correct dimensions 
eofs_projection_LM_sr = varphi.T.reshape(-1,n_lat, n_lon)

### 4th
# Target is Lake Mead and the Predictor is Total Precipitation

# Calculate the lambdas
lambdas_m = S_LM**2 # Lake Mead

# Now, calculate the dot product 
dot_product = X_tp.T @ pcs_lake_mead # @ is used for the dot product and make sure to tranpose the first one to match the shapes

# Now calculate the 
varphi = dot_product/lambdas_m

# At last, we will now reshape it to have the correct dimensions 
eofs_projection_LM_tp = varphi.T.reshape(-1,n_lat, n_lon)

### 5th
# Target is Lake Mead and the Predictor is Temperature

# Calculate the lambdas
lambdas_m = S_LM**2 # Lake Mead

# Now, calculate the dot product 
dot_product = X_temp.T @ pcs_lake_mead # @ is used for the dot product and make sure to tranpose the first one to match the shapes

# Now calculate the 
varphi = dot_product/lambdas_m

# At last, we will now reshape it to have the correct dimensions 
eofs_projection_LM_temp = varphi.T.reshape(-1,n_lat, n_lon)

### 6th
# Target is Lake Mead and the Predictor is Run Off

# Calculate the lambdas
lambdas_m = S_LM**2 # Lake Mead

# Now, calculate the dot product 
dot_product = X_ro.T @ pcs_lake_mead # @ is used for the dot product and make sure to tranpose the first one to match the shapes

# Now calculate the 
varphi = dot_product/lambdas_m

# At last, we will now reshape it to have the correct dimensions 
eofs_projection_LM_ro = varphi.T.reshape(-1,n_lat, n_lon)

## Cartopy with Satellite image:
### Latitudes and longitudes
latitudes = total_precip_f["latitude"].values
longitudes = total_precip_f["longitude"].values

## EOFs, PCs, and the variance explained
## variable for title and eof 
i = 0
eof1 = eofs_projection_LM_sd[i] 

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
ax1.set_title(f"EOF {i+1} Projection using Lake Mead as target and Snow Depth as predictor",fontsize=12.5,) # Title
ax1.set_xlabel("Longitude") # Horizontal axis label
ax1.set_ylabel("Latitude") # Vertical axis label

## Plot the PC time series as well:
fig2, ax2 = plt.subplots(figsize=(10.75, 6.25))
pc_c = pcs_lake_mead[:,i]
# Obtain the time from the data 
time_vals = snow_depth_f["valid_time"].values
# Adjust it to show months rather than years
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y')) # Adjust the format to month, year
fig2.autofmt_xdate() # Use this to prevent overlapping or the dates being crowded
ax2.plot(time_vals,pc_c, color = "steelblue", linewidth= 1.25)
ax2.set_title(f"PC{i+1} time series for Lake Mead (without seasonality)")
ax2.set_xlabel("Time")
ax2.set_ylabel("Amplitude")
ax2.grid()

######## Flipping the Order

### 1st
# Target is Snow Depth and the Predictor is Lake Mead

# Calculate the lambdas
lambdas_m = S_sd**2 # Lake Mead

# Now, calculate the dot product 
dot_product = X_LM.T @ pcs_snow_d # @ is used for the dot product and make sure to tranpose the first one to match the shapes

# Now calculate the 
varphi = dot_product/lambdas_m

# At last, we will now reshape it to have the correct dimensions 
eofs_projection_sd_LM = varphi.T.reshape(-1,n_lat, n_lon)

## Cartopy with Satellite image:
### Latitudes and longitudes
latitudes = total_precip_f["latitude"].values
longitudes = total_precip_f["longitude"].values

## EOFs, PCs, and the variance explained
## variable for title and eof 
i = 0
eof1 = eofs_projection_sd_LM[i] 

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
ax1.set_title(f"EOF {i+1} Projection using Runoff as target and Lake Mead as predictor",fontsize=12.5,) # Title
ax1.set_xlabel("Longitude") # Horizontal axis label
ax1.set_ylabel("Latitude") # Vertical axis label

## Plot the PC time series as well:
fig2, ax2 = plt.subplots(figsize=(10.75, 6.25))
pc_c = pcs_run_off[:,i]
# Obtain the time from the data 
time_vals = snow_depth_f["valid_time"].values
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
ax2.axvspan(time_vals[785], time_vals[1025], color='goldenrod', alpha=0.25, label='Highlighted Window')

######## With Seasonality 

## Data 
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

# Filter/Slice all of our data to match Lake Mead's Time (We will update Lake Mead Later)
snow_depth_f = snow_depth.isel(valid_time=slice(0, 1865))
total_precip_f = total_precip.isel(valid_time=slice(0, 1865))
temperatures_f = temperatures.isel(valid_time=slice(0, 1865))
run_off_f = run_off.isel(valid_time=slice(0, 1865))
snow_melt_f = snow_melt.isel(valid_time=slice(0, 1865))
snow_rate_f = snow_rate.isel(valid_time=slice(0, 1865))

## First let's make the time interval shorter (filter it so that it matches the other data sets)
lake_mead_f = lake_mead.iloc[31380:33245] # Starting date, it ends on February 8th, 2026

## SVD Lake Mead

# Data and Mean Ensemble
water_level = lake_mead_f["pool elevation"]
dates = pd.to_datetime(lake_mead_f["datetime"])
anomaly = water_level - np.mean(water_level , axis = 0)
#seasonality = anomaly.groupby(dates.dt.month).transform("mean")
#anomaly_f = anomaly - seasonality

# Make it into a numpy array
anomaly = anomaly.to_numpy()

## Create Data Matrix
n_time = len(anomaly)
X_LM = anomaly.reshape(n_time, 1)

## SVD 
U_LM, S_LM, Vt_LM = np.linalg.svd(X_LM, full_matrices=False)

## PCs
pcs_lake_mead = U_LM * S_LM # Principal components
variance_explained_lake_mead = (S_LM**2) / np.sum(S_LM**2) # Varience explained

## Time Series

# Create time values:
t_vals = np.arange(0,1865, 1)
fig, ax = plt.subplots(figsize=(8.75, 10.25))
ax.plot(t_vals, pcs_lake_mead)

## SVDs

total_p = total_precip_f["tp"] # Temperature data
anomaly = total_p - total_p.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
# seasonality = anomaly.groupby("valid_time.dayofyear").mean("valid_time") # Use this for day of the year
#seasonality = anomaly.groupby("valid_time.month").mean("valid_time")
## Now take out seasonality from our anomaly
#anomaly = anomaly.groupby("valid_time.month") - seasonality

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

snow_d = snow_depth_f["sd"] # Snow depth data
anomaly = snow_d - snow_d.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
#seasonality = anomaly.groupby("valid_time.month").mean("valid_time")
## Now take out seasonality from our anomaly
#anomaly = anomaly.groupby("valid_time.month") - seasonality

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

temp = temperatures_f["t2m"] # Snow depth data
anomaly = temp - temp.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
#seasonality = anomaly.groupby("valid_time.month").mean("valid_time")
## Now take out seasonality from our anomaly
#anomaly = anomaly.groupby("valid_time.month") - seasonality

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

snow_m = snow_melt_f["smlt"] # Snow depth data
anomaly = snow_m - snow_m.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
#seasonality = anomaly.groupby("valid_time.month").mean("valid_time")
## Now take out seasonality from our anomaly
#anomaly = anomaly.groupby("valid_time.month") - seasonality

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

snow_r = snow_rate_f["avg_tsrwe"] # Snow depth data
anomaly = snow_r - snow_r.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
#seasonality = anomaly.groupby("valid_time.month").mean("valid_time")
## Now take out seasonality from our anomaly
#anomaly = anomaly.groupby("valid_time.month") - seasonality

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

run_o = run_off_f["avg_rorwe"] # Snow depth data
anomaly = run_o - run_o.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
#seasonality = anomaly.groupby("valid_time.month").mean("valid_time")
## Now take out seasonality from our anomaly
#anomaly = anomaly.groupby("valid_time.month") - seasonality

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

## Projection (Flipped)

### 1st
# Target is Lake Mead and the Predictor is Snow Depth

# Calculate the lambdas
lambdas_m = S_sd**2 # Lake Mead

# Now, calculate the dot product 
dot_product = X_LM.T @ pcs_snow_d # @ is used for the dot product and make sure to tranpose the first one to match the shapes

# Now calculate the 
varphi = dot_product/lambdas_m

# At last, we will now reshape it to have the correct dimensions 
eofs_projection_sd_LM = varphi.T.reshape(-1,n_lat, n_lon)

### 2nd
# Target is Lake Mead and the Predictor is Snow Melt

# Calculate the lambdas
lambdas_m = S_sm**2 # Lake Mead

# Now, calculate the dot product 
dot_product = X_LM.T @ pcs_snow_m # @ is used for the dot product and make sure to tranpose the first one to match the shapes

# Now calculate the 
varphi = dot_product/lambdas_m

# At last, we will now reshape it to have the correct dimensions 
eofs_projection_sm_LM = varphi.T.reshape(-1,n_lat, n_lon)

### 3rd
# Target is Lake Mead and the Predictor is Snow Rate

# Calculate the lambdas
lambdas_m = S_sr**2 # Lake Mead

# Now, calculate the dot product 
dot_product = X_LM.T @ pcs_snow_r # @ is used for the dot product and make sure to tranpose the first one to match the shapes

# Now calculate the 
varphi = dot_product/lambdas_m

# At last, we will now reshape it to have the correct dimensions 
eofs_projection_sr_LM = varphi.T.reshape(-1,n_lat, n_lon)

### 4th
# Target is Lake Mead and the Predictor is Total Precipitation

# Calculate the lambdas
lambdas_m = S_tp**2 # Lake Mead

# Now, calculate the dot product 
dot_product = X_LM.T @ pcs_tot_precip # @ is used for the dot product and make sure to tranpose the first one to match the shapes

# Now calculate the 
varphi = dot_product/lambdas_m

# At last, we will now reshape it to have the correct dimensions 
eofs_projection_tp_LM = varphi.T.reshape(-1,n_lat, n_lon)

### 5th
# Target is Lake Mead and the Predictor is Temperature

# Calculate the lambdas
lambdas_m = S_temp**2 # Lake Mead

# Now, calculate the dot product 
dot_product = X_LM.T @ pcs_temp # @ is used for the dot product and make sure to tranpose the first one to match the shapes

# Now calculate the 
varphi = dot_product/lambdas_m

# At last, we will now reshape it to have the correct dimensions 
eofs_projection_temp_LM = varphi.T.reshape(-1,n_lat, n_lon)

### 6th
# Target is Lake Mead and the Predictor is Run Off

# Calculate the lambdas
lambdas_m = S_ro**2 # Lake Mead

# Now, calculate the dot product 
dot_product = X_LM.T @ pcs_run_off # @ is used for the dot product and make sure to tranpose the first one to match the shapes

# Now calculate the 
varphi = dot_product/lambdas_m

# At last, we will now reshape it to have the correct dimensions 
eofs_projection_ro_LM = varphi.T.reshape(-1,n_lat, n_lon)

## Cartopy with Satellite image:
### Latitudes and longitudes
latitudes = total_precip_f["latitude"].values
longitudes = total_precip_f["longitude"].values

## EOFs, PCs, and the variance explained
## variable for title and eof 
i = 0
eof1 = eofs_projection_LM_sd[i] 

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
ax1.set_title(f"EOF {i+1} Projection (Lake Mead as target, and Snow Depth as predictor), VAR={variance_explained_lake_mead[i]*100}%",fontsize=12.5,) # Title
ax1.set_xlabel("Longitude") # Horizontal axis label
ax1.set_ylabel("Latitude") # Vertical axis label

## Plot the PC time series as well:
fig2, ax2 = plt.subplots(figsize=(10.75, 6.25))
pc_c = pcs_lake_mead[:,i]
# Obtain the time from the data 
time_vals = snow_depth_f["valid_time"].values
# Adjust it to show months rather than years
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y')) # Adjust the format to month, year
fig2.autofmt_xdate() # Use this to prevent overlapping or the dates being crowded
ax2.plot(time_vals,pc_c, color = "steelblue", linewidth= 1.25)
ax2.set_title(f"PC{i+1} time series for Lake Mead (with seasonality)")
ax2.set_xlabel("Time")
ax2.set_ylabel

## Cartopy with Satellite image:
### Latitudes and longitudes
latitudes = total_precip_f["latitude"].values
longitudes = total_precip_f["longitude"].values

## EOFs, PCs, and the variance explained
## variable for title and eof 
i = 0
eof1 = eofs_projection_LM_sd[i] 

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
ax1.set_title(f"EOF {i+1} Projection (Lake Mead as target, and Snow Depth as predictor)",fontsize=12.5,) # Title
ax1.set_xlabel("Longitude") # Horizontal axis label
ax1.set_ylabel("Latitude") # Vertical axis label

## Plot the PC time series as well:
fig2, ax2 = plt.subplots(figsize=(10.75, 6.25))
pc_c = pcs_lake_mead[:,i]
# Obtain the time from the data 
time_vals = snow_depth_f["valid_time"].values
# Adjust it to show months rather than years
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y')) # Adjust the format to month, year
fig2.autofmt_xdate() # Use this to prevent overlapping or the dates being crowded
ax2.plot(time_vals,pc_c, color = "steelblue", linewidth= 1.25)
ax2.set_title(f"PC{i+1} time series for Lake Mead (with seasonality)")
ax2.set_xlabel("Time")
ax2.set_ylabel("Amplitude")
ax2.grid()

## End of file