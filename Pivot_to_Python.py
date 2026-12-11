#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Dec 05 23:37:29 2026

@author: juliocastillo-saldana04
"""

## Note: The code included in this file was used in a Jupiter Notebook file
## through Anaconda, if you wish to have the best possible experience or 
## avoid any possible issues, please transfer this code to a Jupiter Notebook
## file. Some libraries might need to be installed, and some data files will
## be needed to run the plots and certain parts of the code. If you encounter
## any errors try opening a Jupiter Notebook and running the code there, and make
## sure all files are in the same folder/directory as the current file.

## Libraries needed 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

### Library needed to handle the given files
import xarray as xr
### Library for the coordinate plot
import cartopy as ct

# Read the data
data = xr.open_dataset("rmtotalprecipnew.nc")

## Read the el nina data as well
data_nina = pd.read_csv("nina4.anom.csv", skiprows=1, names=["Date", "Nina_4_anomaly"])

## Filter the data 
data_nina_filt = data_nina.drop([947, 946, 945, 944])

## Create the plot
fig, ax = plt.subplots(figsize=(12.75,5.25))
ax.plot(data_nina_filt["Date"],data_nina_filt["Nina_4_anomaly"], color = "steelblue", linewidth = 1.25)
ax.set_xlabel("Year")
ax.set_ylabel("Anomaly (in ℃)")
ax.grid()
ax.set_title("Niña 4 Temperature Anomaly Time Series")
plt.savefig('Nina4_timeseries_jccs.png', dpi=250)

## Implement the reduced SVD in python to do a EOF on total precipitation

# Obtain data
total_precip = data["tp"]
anomaly = (total_precip - total_precip.mean(dim="valid_time")).values # remove time mean

## Create Data Matrix
n_time, n_lat, n_lon = anomaly.shape # Obtain the dimensions
X = anomaly.reshape(n_time, n_lat * n_lon) # create the matrix data

## Reduced SVD
U, S, Vt = np.linalg.svd(X, full_matrices=False) # Use full_matrices = False for reduced/economy SVD

## Reshape EOF modes and PCs
eofs = Vt.reshape(-1, n_lat, n_lon) # Make it as we had before we created the data matrix
pcs= U * S # Principal components
variance_explained = (S**2) / np.sum(S**2) # Varience explained

## Create a plot of the EOF and time series 
# Obtain the latitude and longitude
latitudes = data["latitude"].values
longitudes = data["longitude"].values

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
#plt.savefig('EOF_1_Total_Precipitation_PC1_jccs.png', dpi=250)

## Create a plot of the EOF and time series 
# Obtain the latitude and longitude
latitudes = data["latitude"].values
longitudes = data["longitude"].values

# Obtain the first EOF, PC and also the variance explained by this
eof1 = eofs[0]             # Shape: (19, 10)
pc1 = pcs[:, 0]            # Shape: (2089,)
var_exp = variance_explained[0] * 100

# Create the axes and figure 
fig, ax = plt.subplots(figsize = (12.75, 7.25))
## We will first create the heat map
mesh = ax.pcolormesh(longitudes, latitudes, eof1 , cmap='viridis')
color_bar = fig.colorbar(mesh, ax=axes[0], label= "EOF Magnitude")
ax.set_title(f'EOF 1 Pattern ({var_exp:.1f}% Variance Explained)', fontsize=12.5)
ax.set_xlabel('Longitude')
ax.set_ylabel('Latitude')
ax.grid()

## Save the plot to share it later on
#plt.savefig('EOF_1_Total_Precipitation_PC1_jccs.png', dpi=250)

## Create a plot of the EOF and time series 
# Obtain the latitude and longitude
latitudes = data["latitude"].values
longitudes = data["longitude"].values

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
Adjust_v = 10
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

# Save the plot 
#plt.savefig('Projection_cartopy_jccs.png', dpi=250)

## Create a plot of the EOF and time series 
# Obtain the latitude and longitude
latitudes = data["latitude"].values
longitudes = data["longitude"].values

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

# Save the plot 
#plt.savefig('Projection_cartopy_close_jccs.png', dpi=250)

## Temperature data

temp_data = xr.open_dataset("rmtempsnew.nc")

## Do the same thing we did before 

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

# Save the plot 
#plt.savefig('Projection_cartopy_rm_temp_jccs.png', dpi=250)

## Snow Depth Data

snow_depth = xr.open_dataset("rmsnowdpthnew.nc")

## Do the same thing we did before 

## Implement the reduced SVD in python to do a EOF on total precipitation
snow_dp = snow_depth["sd"]
anomaly = (snow_dp - snow_dp.mean(dim="valid_time")).values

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
latitudes = snow_depth["latitude"].values
longitudes = snow_depth["longitude"].values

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
#plt.savefig('EOF_1_Total_rm_temp_PC1_jccs.png', dpi=250)

## Snow Melt data 

snow_melt = xr.open_dataset("rmsnowmeltnew.nc")

## Do the same thing we did before 

## Implement the reduced SVD in python to do a EOF on total precipitation
snow_mt = snow_melt["smlt"]
anomaly = (snow_mt - snow_mt.mean(dim="valid_time")).values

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
latitudes = snow_melt["latitude"].values
longitudes = snow_melt["longitude"].values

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
#plt.savefig('EOF_1_Total_rm_temp_PC1_jccs.png', dpi=250)

## Runoff Data 

## Consider more data 
run_off = xr.open_dataset("rmrunoffnew.nc")

## Do the same thing we did before 

## Implement the reduced SVD in python to do a EOF on total precipitation
rf = run_off["avg_rorwe"]
anomaly = (rf - rf.mean(dim="valid_time")).values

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
latitudes = run_off["latitude"].values
longitudes = run_off["longitude"].values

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
#plt.savefig('EOF_1_Total_rm_temp_PC1_jccs.png', dpi=250)

## Snow Rate data 

## Consider more data 
snow_rate = xr.open_dataset("rmsnowratenew.nc")

## Do the same thing we did before 

## Implement the reduced SVD in python to do a EOF on total precipitation
snow_r = snow_rate["avg_tsrwe"]
anomaly = (snow_r - snow_r.mean(dim="valid_time")).values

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
latitudes = snow_melt["latitude"].values
longitudes = snow_melt["longitude"].values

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
#plt.savefig('EOF_1_Total_rm_temp_PC1_jccs.png', dpi=250)

##  End of file