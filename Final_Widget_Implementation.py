#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Dec 05 23:20:42 2026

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
import matplotlib.patches as patches
### Widgets 
import ipywidgets as widgets 
from ipywidgets import interactive, interact, fixed

## Read all files 
snow_melt = xr.open_dataset("rmsnowmeltnew.nc")
snow_rate = xr.open_dataset("rmsnowratenew.nc")
tot_precip = xr.open_dataset("rmtotalprecipnew.nc")
snow_depth = xr.open_dataset("rmsnowdpthnew.nc")
run_off = xr.open_dataset("rmrunoffnew.nc")
temperature = xr.open_dataset("rmtempsnew.nc")

#### EOFs and PCs with seasonality

# Snow depth
## Do the same thing we did before 

## Implement the reduced SVD in python to do a EOF 
snow_d = snow_depth["sd"]
anomaly = (snow_d - snow_d.mean(dim="valid_time")).values

## Create Data Matrix
n_time, n_lat, n_lon = anomaly.shape # Obtain the dimensions
X = anomaly.reshape(n_time, n_lat * n_lon)

## Reduced SVD
U, S, Vt = np.linalg.svd(X, full_matrices=False)

## Reshape EOF modes and PCs
eofs_snow_depth = Vt.reshape(-1, n_lat, n_lon) # Make it as we had before we created the data matrix
pcs_snow_depth = U * S # Principal components
variance_explained_snow_depth = (S**2) / np.sum(S**2) # Varience explained

# Coordinates
latitudes_snow_depth = snow_melt["latitude"].values
longitudes_snow_depth = snow_melt["longitude"].values

## Run off 

## Implement the reduced SVD in python to do a EOF 
rf = run_off["avg_rorwe"]
anomaly = (rf - rf.mean(dim="valid_time")).values

## Create Data Matrix
n_time, n_lat, n_lon = anomaly.shape # Obtain the dimensions
X = anomaly.reshape(n_time, n_lat * n_lon)

## Reduced SVD
U, S, Vt = np.linalg.svd(X, full_matrices=False)

## Reshape EOF modes and PCs
eofs_rf = Vt.reshape(-1, n_lat, n_lon) # Make it as we had before we created the data matrix
pcs_rf= U * S # Principal components
variance_explained_rf = (S**2) / np.sum(S**2) # Varience explained

# Coordinates
latitudes_run_off = run_off["latitude"].values
longitudes_run_off = run_off["longitude"].values

## Snow melt 

## Do the same thing we did before 

## Implement the reduced SVD in python to do a EOF 
snow_m = snow_melt["smlt"]
anomaly = (snow_m - snow_m.mean(dim="valid_time")).values

## Create Data Matrix
n_time, n_lat, n_lon = anomaly.shape # Obtain the dimensions
X = anomaly.reshape(n_time, n_lat * n_lon)

## Reduced SVD
U, S, Vt = np.linalg.svd(X, full_matrices=False)

## Reshape EOF modes and PCs
eofs_snow_melt = Vt.reshape(-1, n_lat, n_lon) # Make it as we had before we created the data matrix
pcs_snow_melt = U * S # Principal components
variance_explained_snow_melt = (S**2) / np.sum(S**2) # Varience explained

# Coordinates
latitudes_snow_melt = snow_melt["latitude"].values

## Temperatures 

## Implement the reduced SVD in python to do a EOF 
temp = temperature["t2m"]
anomaly = (temp - temp.mean(dim="valid_time")).values

## Create Data Matrix
n_time, n_lat, n_lon = anomaly.shape # Obtain the dimensions
X = anomaly.reshape(n_time, n_lat * n_lon)

## Reduced SVD
U, S, Vt = np.linalg.svd(X, full_matrices=False)

## Reshape EOF modes and PCs
eofs_temp = Vt.reshape(-1, n_lat, n_lon) # Make it as we had before we created the data matrix
pcs_temp = U * S # Principal components
variance_explained_temp = (S**2) / np.sum(S**2) # Varience explained

# Coordinates
latitudes_temp = temperature["latitude"].values
longitudes_temp = temperature["longitude"].values

## Total Precipitation

## Implement the reduced SVD in python to do a EOF on total precipitation
total_prp = tot_precip["tp"]
anomaly = (total_prp - total_prp.mean(dim="valid_time")).values

## Create Data Matrix
n_time, n_lat, n_lon = anomaly.shape # Obtain the dimensions
X = anomaly.reshape(n_time, n_lat * n_lon)

## Reduced SVD
U, S, Vt = np.linalg.svd(X, full_matrices=False)

## Reshape EOF modes and PCs
eofs_tot_precip = Vt.reshape(-1, n_lat, n_lon) # Make it as we had before we created the data matrix
pcs_tot_precip = U * S # Principal components
variance_explained_tot_precip = (S**2) / np.sum(S**2) # Varience explained

# Coordinates
latitudes_tot_precip = tot_precip["latitude"].values
longitudes_tot_precip = tot_precip["longitude"].values

## Snow rate 

## Implement the reduced SVD in python to do a EOF on total precipitation
snow_r = snow_rate["avg_tsrwe"]
anomaly = (snow_r - snow_r.mean(dim="valid_time")).values

## Create Data Matrix
n_time, n_lat, n_lon = anomaly.shape # Obtain the dimensions
X = anomaly.reshape(n_time, n_lat * n_lon)

## Reduced SVD
U, S, Vt = np.linalg.svd(X, full_matrices=False)

## Reshape EOF modes and PCs
eofs_snow_rate = Vt.reshape(-1, n_lat, n_lon) # Make it as we had before we created the data matrix
pcs_snow_rate = U * S # Principal components
variance_explained_snow_rate = (S**2) / np.sum(S**2) # Varience explained

# Coordinates
latitudes_snow_rate = snow_rate["latitude"].values
longitudes_snow_rate = snow_rate["longitude"].values

######## EOFs and PCs without seasonality 

## Run off 

## Implement the reduced SVD in python to do a EOF 
rf_s = run_off["avg_rorwe"]
anomaly = rf_s - rf_s.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
seasonality = anomaly.groupby("valid_time.month").mean("valid_time")
## Now take out seasonality from our anomaly
anomaly = anomaly.groupby("valid_time.month") - seasonality

## Conver to a numpy array for the SVD
anomaly = anomaly.values

## Create Data Matrix
n_time, n_lat, n_lon = anomaly.shape # Obtain the dimensions
X_ro_s = anomaly.reshape(n_time, n_lat * n_lon)

## Reduced SVD
U_ro_s, S_ro_s, Vt_ro_s = np.linalg.svd(X_ro_s, full_matrices=False)

## Reshape EOF modes and PCs
eofs_ro_s = Vt_ro_s.reshape(-1, n_lat, n_lon) # Make it as we had before we created the data matrix
pcs_ro_s = U_ro_s * S_ro_s # Principal components
variance_explained_ro_s = (S_ro_s**2) / np.sum(S_ro_s**2) # Varience explained

# Coordinates
latitudes_run_off_s = run_off["latitude"].values
longitudes_run_off_s = run_off["longitude"].values

## Snow Melt

## Implement the reduced SVD in python to do a EOF 
sm_s = snow_melt['smlt']
anomaly = sm_s - sm_s.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
seasonality = anomaly.groupby("valid_time.month").mean("valid_time")
## Now take out seasonality from our anomaly
anomaly = anomaly.groupby("valid_time.month") - seasonality

## Conver to a numpy array for the SVD
anomaly = anomaly.values

## Create Data Matrix
n_time, n_lat, n_lon = anomaly.shape # Obtain the dimensions
X_sm_s = anomaly.reshape(n_time, n_lat * n_lon)

## Reduced SVD
U_sm_s, S_sm_s, Vt_sm_s = np.linalg.svd(X_sm_s, full_matrices=False)

## Reshape EOF modes and PCs
eofs_sm_s = Vt_sm_s.reshape(-1, n_lat, n_lon) # Make it as we had before we created the data matrix
pcs_sm_s = U_sm_s * S_sm_s # Principal components
variance_explained_sm_s = (S_sm_s**2) / np.sum(S_sm_s**2) # Varience explained

# Coordinates
latitudes_snow_melt_s = snow_melt["latitude"].values
longitudes_snow_melt_s = snow_melt["longitude"].values

## Snow Rate

## Implement the reduced SVD in python to do a EOF 
sr_s = snow_rate['avg_tsrwe']
anomaly = sr_s - sr_s.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
seasonality = anomaly.groupby("valid_time.month").mean("valid_time")
## Now take out seasonality from our anomaly
anomaly = anomaly.groupby("valid_time.month") - seasonality

## Conver to a numpy array for the SVD
anomaly = anomaly.values

## Create Data Matrix
n_time, n_lat, n_lon = anomaly.shape # Obtain the dimensions
X_sr_s = anomaly.reshape(n_time, n_lat * n_lon)

## Reduced SVD
U_sr_s, S_sr_s, Vt_sr_s = np.linalg.svd(X_sr_s, full_matrices=False)

## Reshape EOF modes and PCs
eofs_sr_s = Vt_sr_s.reshape(-1, n_lat, n_lon) # Make it as we had before we created the data matrix
pcs_sr_s = U_sr_s * S_sr_s # Principal components
variance_explained_sr_s = (S_sr_s**2) / np.sum(S_sr_s**2) # Varience explained

# Coordinates
latitudes_snow_rate_s = snow_rate["latitude"].values
longitudes_snow_rate_s = snow_rate["longitude"].values

## Snow Depth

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

## Total Precipitation 

## Implement the reduced SVD in python to do a EOF 
tp_s = tot_precip['tp']
anomaly = tp_s - tp_s.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
seasonality = anomaly.groupby("valid_time.month").mean("valid_time")
## Now take out seasonality from our anomaly
anomaly = anomaly.groupby("valid_time.month") - seasonality

## Conver to a numpy array for the SVD
anomaly = anomaly.values

## Create Data Matrix
n_time, n_lat, n_lon = anomaly.shape # Obtain the dimensions
X_tp_s = anomaly.reshape(n_time, n_lat * n_lon)

## Reduced SVD
U_tp_s, S_tp_s, Vt_tp_s = np.linalg.svd(X_tp_s, full_matrices=False)

## Reshape EOF modes and PCs
eofs_tp_s = Vt_tp_s.reshape(-1, n_lat, n_lon) # Make it as we had before we created the data matrix
pcs_tp_s = U_tp_s * S_tp_s # Principal components
variance_explained_tp_s = (S_tp_s**2) / np.sum(S_tp_s**2) # Varience explained

# Coordinates
latitudes_tot_precip_s = tot_precip["latitude"].values
longitudes_tot_precip_s = tot_precip["longitude"].values

## Temperatures

## Implement the reduced SVD in python to do a EOF 
temp_s = temperature['t2m']
anomaly = temp_s - temp_s.mean(dim="valid_time") # Take out the time mean
## Calculate the effect from seasonality
seasonality = anomaly.groupby("valid_time.month").mean("valid_time")
## Now take out seasonality from our anomaly
anomaly = anomaly.groupby("valid_time.month") - seasonality

## Conver to a numpy array for the SVD
anomaly = anomaly.values

## Create Data Matrix
n_time, n_lat, n_lon = anomaly.shape # Obtain the dimensions
X_temp_s = anomaly.reshape(n_time, n_lat * n_lon)

## Reduced SVD
U_temp_s, S_temp_s, Vt_temp_s = np.linalg.svd(X_temp_s, full_matrices=False)

## Reshape EOF modes and PCs
eofs_temp_s = Vt_temp_s.reshape(-1, n_lat, n_lon) # Make it as we had before we created the data matrix
pcs_temp_s = U_temp_s * S_temp_s # Principal components
variance_explained_temp_s = (S_temp_s**2) / np.sum(S_temp_s**2) # Varience explained

# Coordinates
latitudes_temp_s = temperature["latitude"].values
longitudes_temp_s = temperature["longitude"].values


############## Revised Widget

## Improved Widgets with Cartopy and Satellite Images
# Library needed
import cartopy.io.img_tiles as cimgt
# We now define the plot that we will make interactive with our widgets
def eof_pc_widget_revised(data_name, pc, eof):
    ## Create a plot of the EOF and time series 
    
    ## EOFs and PCs with seasonality: 
    if data_name == "snow rate":
        # Adjust values for this data
        latitudes = snow_rate["latitude"].values
        longitudes = snow_rate["longitude"].values
        eofs = eofs_snow_rate 
        pcs = pcs_snow_rate
        variance_explained = variance_explained_snow_rate
    elif data_name == "snow depth":
        # Adjust values for this data
        latitudes = snow_depth["latitude"].values
        longitudes = snow_depth["longitude"].values
        eofs = eofs_snow_depth 
        pcs = pcs_snow_depth
        variance_explained = variance_explained_snow_depth
    elif data_name == "snow melt":
        # Adjust values for this data
        latitudes = snow_melt["latitude"].values
        longitudes = snow_melt["longitude"].values
        eofs = eofs_snow_melt 
        pcs = pcs_snow_melt
        variance_explained = variance_explained_snow_melt
    elif data_name == "temperature":
        # Adjust values for this data
        latitudes = temperature["latitude"].values
        longitudes = temperature["longitude"].values
        eofs = eofs_temp
        pcs = pcs_temp
        variance_explained = variance_explained_temp
    elif data_name == "runoff":
        # Adjust values for this data
        latitudes = run_off["latitude"].values
        longitudes = run_off["longitude"].values
        eofs = eofs_rf
        pcs = pcs_rf
        variance_explained = variance_explained_rf
    elif data_name == "total precipitation":
        # Adjust values for this data
        latitudes = tot_precip["latitude"].values
        longitudes = tot_precip["longitude"].values
        eofs = eofs_tot_precip
        pcs = pcs_tot_precip
        variance_explained = variance_explained_tot_precip
        
    ## EOFs and PCs without Seasonality:
    
    elif data_name == "snow rate (s)":
        # Adjust values for this data
        latitudes = snow_rate["latitude"].values
        longitudes = snow_rate["longitude"].values
        eofs = eofs_sr_s 
        pcs = pcs_sr_s
        variance_explained = variance_explained_sr_s
    elif data_name == "snow depth (s)":
        # Adjust values for this data
        latitudes = snow_depth["latitude"].values
        longitudes = snow_depth["longitude"].values
        eofs = eofs_sd_s
        pcs = pcs_sd_s
        variance_explained = variance_explained_sd_s
    elif data_name == "snow melt (s)":
        # Adjust values for this data
        latitudes = snow_melt["latitude"].values
        longitudes = snow_melt["longitude"].values
        eofs = eofs_sm_s 
        pcs = pcs_sm_s
        variance_explained = variance_explained_sm_s
    elif data_name == "temperature (s)":
        # Adjust values for this data
        latitudes = temperature["latitude"].values
        longitudes = temperature["longitude"].values
        eofs = eofs_temp_s
        pcs = pcs_temp_s
        variance_explained = variance_explained_temp_s
    elif data_name == "runoff (s)":
        # Adjust values for this data
        latitudes = run_off["latitude"].values
        longitudes = run_off["longitude"].values
        eofs = eofs_ro_s
        pcs = pcs_ro_s
        variance_explained = variance_explained_ro_s
    elif data_name == "total precipitation (s)":
        # Adjust values for this data
        latitudes = tot_precip["latitude"].values
        longitudes = tot_precip["longitude"].values
        eofs = eofs_tp_s
        pcs = pcs_tp_s
        variance_explained = variance_explained_tp_s
    else:
        print("Data is not available")
        return 

    ## Now we simply plot the desired EOF and PC after handling which data the user wants to plot:
    
    # Obtain the first EOF, PC and also the variance explained by this
    eof_c = eofs[eof-1]             # Shape: (19, 10)
    pc_c = pcs[:, pc-1]            # Shape: (2089,)
    var_exp = variance_explained[eof-1] * 100

    # Create the axes and figure 
    fig1, axes = plt.subplots(nrows =2, figsize = (12.75, 8.25),constrained_layout=True)
    ## We will first create the heat map
    mesh = axes[0].pcolormesh(longitudes, latitudes, eof_c , cmap='viridis')
    color_bar = fig1.colorbar(mesh, ax=axes[0], label= "EOF Magnitude")
    axes[0].set_title(f'EOF {eof} Pattern ({var_exp:.1f}% Variance Explained)', fontsize=12.5)
    axes[0].set_xlabel('Longitude')
    axes[0].set_ylabel('Latitude')
    axes[0].grid()

    ## We will now create the time series for the principal component 
    # Obtain the time from the data 
    time_vals = snow_melt["valid_time"].values
    # Adjust it to show months rather than years
    axes[1].xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter('%b %Y')) # Adjust the format to month, year
    fig1.autofmt_xdate() # Use this to prevent overlapping or the dates being crowded
    axes[1].plot(time_vals,pc_c, color = "steelblue", linewidth= 1.25)
    axes[1].set_title(f'PC {pc} Time Series', fontsize = 12.5)
    axes[1].set_xlabel("Time")
    axes[1].set_ylabel("Amplitude")
    axes[1].grid()
    

    ## Now, also include the cartopy map/plot because we can 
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
    mesh = ax.pcolormesh(longitudes,latitudes,eof_c, cmap="viridis", alpha=0.55,transform=ct.crs.PlateCarree(),) # Alpha controls the transparency

    ## Add map features, such as coastiles, borders, and a states
    ax.add_feature(ct.feature.COASTLINE, linewidth=1.0, edgecolor="black")
    ax.add_feature(ct.feature.BORDERS, linestyle=":", linewidth=0.5, edgecolor="black")
    ax.add_feature(ct.feature.STATES, edgecolor="black", linewidth=0.7)

    ## Add labels for the latitude and longitude gridlines 
    ax.gridlines(draw_labels=True, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")


    ## Add the color bar, the title, and the labels for the horizontal and vertical axis
    color_bar = fig.colorbar(mesh, ax=ax, label="EOF Magnitude") # Color bar
    ax.set_title(f"EOF{eof} Heatmap with Satellite Background ({var_exp:.1f}% Variance Explained)",fontsize=12.5,) # Title
    ax.set_xlabel("Longitude") # Horizontal axis label
    ax.set_ylabel("Latitude") # Vertical axis label  
    
# Creating sliders, and a dropdown using widgets for the inputs of our new defined function
EOF_Slider = widgets.IntSlider(value=1, min = 1, max=10, step=1, description ="Current EOF") # Default value of 1
PC_Slider = widgets.IntSlider(value=1, min = 1, max=10, step=1, description ="Current PC") # Default value of 1
Data_Dropdown = widgets.Dropdown(
    options=["snow depth", "snow rate", "snow melt", 'temperature', "runoff", "total precipitation",
             "snow depth (s)", "snow rate (s)", "snow melt (s)", 'temperature (s)', "runoff (s)", "total precipitation (s)"],
    value="total precipitation",
    description='Data:',)

# Interactive plot, using the function and all of its inputs (including the sliders)
InteractivePlot1 = interactive(eof_pc_widget_revised, data_name = Data_Dropdown,
                               pc = PC_Slider, eof = EOF_Slider)
# Now display the widget
display(InteractivePlot1)

## End of file