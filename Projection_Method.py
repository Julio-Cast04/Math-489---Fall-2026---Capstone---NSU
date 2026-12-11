#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Dec 05 23:58:07 2026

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

## Read the data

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
ax1.set_title(f"EOF {i+1} Heatmap with Satellite Background (Temp target, SD predictor)",fontsize=12.5,) # Title
ax1.set_xlabel("Longitude") # Horizontal axis label
ax1.set_ylabel("Latitude") # Vertical axis label

## Plot the PC time series as well:
fig2, ax2 = plt.subplots(figsize=(8.50, 5.25))
pc_c = pcs_temp[:,0]
ax2.plot(pc_c, color = "steelblue", linewidth= 1.25)
ax2.set_title("PC1 time series for Target Variable (Temp)")
ax2.set_xlabel("Time step (in days)")
ax2.set_ylabel("Amplitude")
ax2.grid()

## Removing the first EOF mode from all our data approach:

## 1st Attempt using Total Precipitation data 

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

## Now Remove the First Mode from our data 

# Calculate the first mode
first_mode_tp = (U_tp[:, 0:1] * S_tp[0]) @ Vt_tp[0:1, :]

# Subtract the first mode from our data 
X_tp_filt = X_tp - first_mode_tp

# Re-run the SVD again for our filtered data 
U_tp_f, S_tp_f, Vt_tp_f = np.linalg.svd(X_tp_filt, full_matrices=False)


## Reshape EOF modes and PCs
eofs_tot_precip_f = Vt_tp_f.reshape(-1, n_lat, n_lon) # Make it as we had before we created the data matrix
pcs_tot_precip_f = U_tp_f * S_tp_f # Principal components
variance_explained_tot_precip_f = (S_tp_f**2) / np.sum(S_tp_f**2) # Varience explained

## 2nd attempt, now for the Temperature data

temp = temperatures["t2m"] # Temperature data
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

## Now Remove the First Mode from our data 

# Calculate the first mode
first_mode_temp = (U_temp[:, 0:1] * S_temp[0]) @ Vt_temp[0:1, :]

# Subtract the first mode from our data 
X_temp_filt = X_temp - first_mode_temp

# Re-run the SVD again for our filtered data 
U_temp_f, S_temp_f, Vt_temp_f = np.linalg.svd(X_temp_filt, full_matrices=False)


## Reshape EOF modes and PCs
eofs_temp_f = Vt_temp_f.reshape(-1, n_lat, n_lon) # Make it as we had before we created the data matrix
pcs_temp_f = U_temp_f * S_temp_f # Principal components
variance_explained_temp_f = (S_temp_f**2) / np.sum(S_temp_f**2) # Varience explained

## 3rd attempt, now for the Snow Depth data 

snow_d = snow_depth["sd"] # Temperature data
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

## Now Remove the First Mode from our data 

# Calculate the first mode
first_mode_sd = (U_sd[:, 0:1] * S_sd[0]) @ Vt_sd[0:1, :]

# Subtract the first mode from our data 
X_sd_filt = X_sd - first_mode_sd 

# Re-run the SVD again for our filtered data 
U_sd_f, S_sd_f, Vt_sd_f = np.linalg.svd(X_sd_filt, full_matrices=False)


## Reshape EOF modes and PCs
eofs_snow_depth_f = Vt_sd_f.reshape(-1, n_lat, n_lon) # Make it as we had before we created the data matrix
pcs_snow_depth_f = U_sd_f * S_sd_f # Principal components
variance_explained_snow_depth_f = (S_sd_f**2) / np.sum(S_sd_f**2) # Varience explained

## Use the New EOFs PCs from above:

## Cartopy with Satellite image:
### Latitudes and longitudes
latitudes = total_precip["latitude"].values
longitudes = total_precip["longitude"].values

## EOFs, PCs, and the variance explained
## variable for title and eof 
i = 0
eof1 = eofs_tot_precip_f[i] 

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
ax1.set_title(f"EOF {i+1} Heatmap with Satellite Background for Filtered Total Precipitation",fontsize=12.5,) # Title
ax1.set_xlabel("Longitude") # Horizontal axis label
ax1.set_ylabel("Latitude") # Vertical axis label

## Plot the PC time series as well:
fig2, ax2 = plt.subplots(figsize=(10.75, 6.25))
pc_c = pcs_tot_precip_f[:,0]
# Obtain the time from the data 
time_vals = total_precip["valid_time"].values
# Adjust it to show months rather than years
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y')) # Adjust the format to month, year
fig2.autofmt_xdate() # Use this to prevent overlapping or the dates being crowded
ax2.plot(time_vals, pc_c, color = "steelblue", linewidth= 1.25)
ax2.set_title("PC1 time series for Filtered Total Precipitation")
ax2.set_xlabel("Time step (in days)")
ax2.set_ylabel("Amplitude")
ax2.grid()

## Use the New EOFs PCs from above:

## Cartopy with Satellite image:
### Latitudes and longitudes
latitudes = total_precip["latitude"].values
longitudes = total_precip["longitude"].values

## EOFs, PCs, and the variance explained
## variable for title and eof 
i = 1
eof1 = eofs_snow_depth_f[i] 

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
ax1.set_title(f"EOF {i+1} Heatmap with Satellite Background for Filtered Snow Depth",fontsize=12.5,) # Title
ax1.set_xlabel("Longitude") # Horizontal axis label
ax1.set_ylabel("Latitude") # Vertical axis label

## Plot the PC time series as well:
fig2, ax2 = plt.subplots(figsize=(10.75, 6.25))
pc_c = pcs_snow_depth_f[:,i]
# Obtain the time from the data 
time_vals = snow_depth["valid_time"].values
# Adjust it to show months rather than years
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y')) # Adjust the format to month, year
fig2.autofmt_xdate() # Use this to prevent overlapping or the dates being crowded
ax2.plot(time_vals,pc_c, color = "steelblue", linewidth= 1.25)
ax2.set_title(f"PC{i+1} time series for Filtered Snow Depth")
ax2.set_xlabel("Time step (in days)")
ax2.set_ylabel("Amplitude")
ax2.grid()

## Use the New EOFs PCs from above:

## Cartopy with Satellite image:
### Latitudes and longitudes
latitudes = temperatures["latitude"].values
longitudes = temperatures["longitude"].values

## EOFs, PCs, and the variance explained
## variable for title and eof 
i = 0
eof1 = eofs_temp_f[i] 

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
ax1.set_title(f"EOF {i+1} Heatmap with Satellite Background for Filtered Temperature",fontsize=12.5,) # Title
ax1.set_xlabel("Longitude") # Horizontal axis label
ax1.set_ylabel("Latitude") # Vertical axis label

## Plot the PC time series as well:
fig2, ax2 = plt.subplots(figsize=(8.50, 5.25))
pc_c = pcs_temp_f[:,0]
ax2.plot(pc_c, color = "steelblue", linewidth= 1.25)
ax2.set_title("PC1 time series for Filtered Temperature")
ax2.set_xlabel("Time step (in days)")
ax2.set_ylabel("Amplitude")
ax2.grid()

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
i = 1
eof1 = eofs_snow_depth_f[i] 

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
ax1.set_title(f"EOF {i+1} Heatmap with Satellite Background for Filtered Snow Depth",fontsize=12.5,) # Title
ax1.set_xlabel("Longitude") # Horizontal axis label
ax1.set_ylabel("Latitude") # Vertical axis label

## Plot the PC time series as well:
fig2, ax2 = plt.subplots(figsize=(10.75, 6.25))
pc_c = pcs_snow_depth_f[:,i]
# Obtain the time from the data 
time_vals = snow_depth["valid_time"].values
# Adjust it to show months rather than years
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y')) # Adjust the format to month, year
fig2.autofmt_xdate() # Use this to prevent overlapping or the dates being crowded
ax2.plot(time_vals,pc_c, color = "steelblue", linewidth= 1.25)
ax2.set_title(f"PC{i+1} time series for Filtered Snow Depth")
ax2.set_xlabel("Time step (in days)")
ax2.set_ylabel("Amplitude")
ax2.grid()

## End of file