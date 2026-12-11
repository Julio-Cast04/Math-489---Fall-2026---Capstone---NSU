#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Dec 05 23:11:39 2026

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

## Now, we will perform the SVD in all of them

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
longitudes_snow_melt = snow_melt["longitude"].values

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

## Implement the reduced SVD in python to do a EOF on total precipitation
def eof_pc_by_svd(data, column, eof, pc):
    # Handle the data and create anomaly by subtracting the mean
    data_filt = data[str(column)]
    anomaly = (data_filt - data_filt.mean(dim="valid_time")).values
    # Create Data matrix
    n_time, n_lat, n_lon = anomaly.shape # Obtain the dimensions
    X = anomaly.reshape(n_time, n_lat * n_lon)
    ## Reduced SVD
    U, S, Vt = np.linalg.svd(X, full_matrices=False) # Set full_matrices equal to false fir reduced SVD
    ## Reshape EOF modes and PCs
    eofs = Vt.reshape(-1, n_lat, n_lon) # Make it as we had before we created the data matrix
    pcs= U * S # Principal components
    variance_explained = (S**2) / np.sum(S**2) # Varience explained

    ## Now, we will get to choose which eof and pc we want to plot.
    
    ## Create a plot of the EOF and time series 
    # Obtain the latitude and longitude
    latitudes = data["latitude"].values
    longitudes = data["longitude"].values

    # Obtain the first EOF, PC and also the variance explained by this
    eof_c = eofs[eof]             # Shape: (19, 10)
    pc_c = pcs[:, pc]            # Shape: (2089,)
    var_exp = variance_explained[eof] * 100

    # Create the axes and figure 
    fig1, axes = plt.subplots(nrows =2, figsize = (12.75, 7.25),constrained_layout=True)
    ## We will first create the heat map
    mesh = axes[0].pcolormesh(longitudes, latitudes, eof_c , cmap='viridis')
    color_bar = fig1.colorbar(mesh, ax=axes[0], label= "EOF Magnitude")
    axes[0].set_title(f'EOF {eof + 1} Pattern ({var_exp:.1f}% Variance Explained)', fontsize=12.5)
    axes[0].set_xlabel('Longitude')
    axes[0].set_ylabel('Latitude')
    axes[0].grid()

    ## We will now create the time series for the principal component 
    axes[1].plot(pc_c, color = "steelblue", linewidth= 1.25)
    axes[1].set_title(f'PC {pc+1} Time Series', fontsize = 12.5)
    axes[1].set_xlabel("Time step")
    axes[1].set_ylabel("Amplitude")
    axes[1].grid()

    ## Now, also include the cartopy map/plot because we can 
    
    # Create the axes and figure 
    fig2, ax = plt.subplots(figsize = (12.75, 7.25),subplot_kw={"projection": ct.crs.PlateCarree()})

    ## Adjust the limits of the plot
    min_lat = latitudes.min()
    max_lat = latitudes.max()
    min_long = longitudes.min()
    max_long = longitudes.max()
    Adjust_v = 5
    ax.set_extent([min_long - Adjust_v, max_long + Adjust_v, min_lat - Adjust_v, max_lat + Adjust_v], crs= ct.crs.PlateCarree())

    ## We will first create the heat map, adjust it to now match the transformation by the projection we used
    mesh = ax.pcolormesh(longitudes, latitudes, eof_c , cmap='viridis', transform = ct.crs.PlateCarree())

    ## We will now add map features 
    ax.add_feature(ct.feature.COASTLINE, linewidth=1.0)
    ax.add_feature(ct.feature.BORDERS, linestyle=":", linewidth=0.5)
    ax.add_feature(ct.feature.LAND, facecolor="lightgray", alpha=0.3)
    ax.add_feature(ct.feature.STATES, facecolor= "palegoldenrod", alpha =0.175)

    # Add latitude / longitude gridlines with labels
    ax.gridlines(draw_labels=True, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")

    # Add a color bar, title, and then labels
    color_bar = fig2.colorbar(mesh, ax=ax, label= "EOF Magnitude")
    ax.set_title(f'EOF {eof+1} Pattern ({var_exp:.1f}% Variance Explained)', fontsize=12.5)
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    
# Create a new function for the widget
def eof_pc_calculator(data, column):
    # Handle the data and create anomaly by subtracting the mean
    data_filt = data[str(column)]
    anomaly = (data_filt - data_filt.mean(dim="valid_time")).values
    # Create Data matrix
    n_time, n_lat, n_lon = anomaly.shape # Obtain the dimensions
    X = anomaly.reshape(n_time, n_lat * n_lon)
    ## Reduced SVD
    U, S, Vt = np.linalg.svd(X, full_matrices=False) # Set full_matrices equal to false fir reduced SVD
    ## Reshape EOF modes and PCs
    eofs = Vt.reshape(-1, n_lat, n_lon) # Make it as we had before we created the data matrix
    pcs= U * S # Principal components
    variance_explained = (S**2) / np.sum(S**2) # Varience explained
    return eofs, pcs, variance_explained

# We now define the plot that we will make interactive with our widgets
def eof_pc_widget(data, eofs, pcs, variance_explained, pc, eof):
    ## Create a plot of the EOF and time series 
    # Obtain the latitude and longitude
    latitudes = data["latitude"].values
    longitudes = data["longitude"].values

    # Obtain the first EOF, PC and also the variance explained by this
    eof_c = eofs[eof]             # Shape: (19, 10)
    pc_c = pcs[:, pc]            # Shape: (2089,)
    var_exp = variance_explained[eof] * 100

    # Create the axes and figure 
    fig1, axes = plt.subplots(nrows =2, figsize = (12.75, 7.25),constrained_layout=True)
    ## We will first create the heat map
    mesh = axes[0].pcolormesh(longitudes, latitudes, eof_c , cmap='viridis')
    color_bar = fig1.colorbar(mesh, ax=axes[0], label= "EOF Magnitude")
    axes[0].set_title(f'EOF {eof + 1} Pattern ({var_exp:.1f}% Variance Explained)', fontsize=12.5)
    axes[0].set_xlabel('Longitude')
    axes[0].set_ylabel('Latitude')
    axes[0].grid()

    ## We will now create the time series for the principal component 
    axes[1].plot(pc_c, color = "steelblue", linewidth= 1.25)
    axes[1].set_title(f'PC {pc+1} Time Series', fontsize = 12.5)
    axes[1].set_xlabel("Time step")
    axes[1].set_ylabel("Amplitude")
    axes[1].grid()

    ## Now, also include the cartopy map/plot because we can 
    
    # Create the axes and figure 
    fig2, ax = plt.subplots(figsize = (12.75, 7.25),subplot_kw={"projection": ct.crs.PlateCarree()})

    ## Adjust the limits of the plot
    min_lat = latitudes.min()
    max_lat = latitudes.max()
    min_long = longitudes.min()
    max_long = longitudes.max()
    Adjust_v = 5
    ax.set_extent([min_long - Adjust_v, max_long + Adjust_v, min_lat - Adjust_v, max_lat + Adjust_v], crs= ct.crs.PlateCarree())

    ## We will first create the heat map, adjust it to now match the transformation by the projection we used
    mesh = ax.pcolormesh(longitudes, latitudes, eof_c , cmap='viridis', transform = ct.crs.PlateCarree())

    ## We will now add map features 
    ax.add_feature(ct.feature.COASTLINE, linewidth=1.0)
    ax.add_feature(ct.feature.BORDERS, linestyle=":", linewidth=0.5)
    ax.add_feature(ct.feature.LAND, facecolor="lightgray", alpha=0.3)
    ax.add_feature(ct.feature.STATES, facecolor= "palegoldenrod", alpha =0.175)

    # Add latitude / longitude gridlines with labels
    ax.gridlines(draw_labels=True, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")

    # Add a color bar, title, and then labels
    color_bar = fig2.colorbar(mesh, ax=ax, label= "EOF Magnitude")
    ax.set_title(f'EOF {eof+1} Pattern ({var_exp:.1f}% Variance Explained)', fontsize=12.5)
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')

## Now let's create slider for the eof and pc time series

# Use the first function to calculate the EOFs, and PCs
Data = xr.open_dataset("rmtempsnew.nc") # Data 
eofs, pcs, variance_explained = eof_pc_calculator(Data, "t2m")

# Creating sliders, and a dropdown using widgets for the inputs of our new defined function
EOF_Slider = widgets.IntSlider(value=1, min = 0, max=10, step=1, description ="Current EOF") # Default value of 0
PC_Slider = widgets.IntSlider(value=1, min = 0, max=10, step=1, description ="Current PC") # Default value of 0

# Interactive plot, using the function and all of its inputs (including the sliders)
InteractivePlot1 = interactive(eof_pc_widget, data = fixed(Data), eofs = fixed(eofs), pcs = fixed(pcs), variance_explained = fixed(variance_explained),
                               pc = PC_Slider, eof = EOF_Slider)
# Now display the widget
display(InteractivePlot1)

# We now define the plot that we will make interactive with our widgets
def eof_pc_widget_dd(data_name, pc, eof):
    ## Create a plot of the EOF and time series 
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
    elif data_name == "run off":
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
    else:
        print("Data is not available")
        return 

    ## Now we simply plot the desired EOF and PC after handling which data the user wants to plot:
    
    # Obtain the first EOF, PC and also the variance explained by this
    eof_c = eofs[eof]             # Shape: (19, 10)
    pc_c = pcs[:, pc]            # Shape: (2089,)
    var_exp = variance_explained[eof] * 100

    # Create the axes and figure 
    fig1, axes = plt.subplots(nrows =2, figsize = (12.75, 7.25),constrained_layout=True)
    ## We will first create the heat map
    mesh = axes[0].pcolormesh(longitudes, latitudes, eof_c , cmap='viridis')
    color_bar = fig1.colorbar(mesh, ax=axes[0], label= "EOF Magnitude")
    axes[0].set_title(f'EOF {eof + 1} Pattern ({var_exp:.1f}% Variance Explained)', fontsize=12.5)
    axes[0].set_xlabel('Longitude')
    axes[0].set_ylabel('Latitude')
    axes[0].grid()

    ## We will now create the time series for the principal component 
    axes[1].plot(pc_c, color = "steelblue", linewidth= 1.25)
    axes[1].set_title(f'PC {pc+1} Time Series', fontsize = 12.5)
    axes[1].set_xlabel("Time step")
    axes[1].set_ylabel("Amplitude")
    axes[1].grid()

    ## Now, also include the cartopy map/plot because we can 
    
    # Create the axes and figure 
    fig2, ax = plt.subplots(figsize = (12.75, 7.25),subplot_kw={"projection": ct.crs.PlateCarree()})

    ## Adjust the limits of the plot
    min_lat = latitudes.min()
    max_lat = latitudes.max()
    min_long = longitudes.min()
    max_long = longitudes.max()
    Adjust_v = 5
    ax.set_extent([min_long - Adjust_v, max_long + Adjust_v, min_lat - Adjust_v, max_lat + Adjust_v], crs= ct.crs.PlateCarree())

    ## We will first create the heat map, adjust it to now match the transformation by the projection we used
    mesh = ax.pcolormesh(longitudes, latitudes, eof_c , cmap='viridis', transform = ct.crs.PlateCarree())

    ## We will now add map features 
    ax.add_feature(ct.feature.COASTLINE, linewidth=1.0)
    ax.add_feature(ct.feature.BORDERS, linestyle=":", linewidth=0.5)
    ax.add_feature(ct.feature.LAND, facecolor="lightgray", alpha=0.3)
    ax.add_feature(ct.feature.STATES, facecolor= "palegoldenrod", alpha =0.175)

    # Add latitude / longitude gridlines with labels
    ax.gridlines(draw_labels=True, linewidth=0.5, color="gray", alpha=0.5, linestyle="--")

    # Add a color bar, title, and then labels
    color_bar = fig2.colorbar(mesh, ax=ax, label= "EOF Magnitude")
    ax.set_title(f'EOF {eof+1} Pattern ({var_exp:.1f}% Variance Explained)', fontsize=12.5)
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    
# Interactive plot, using the function and all of its inputs (including the sliders)
InteractivePlot1 = interactive(eof_pc_widget_dd, data_name = Data_Dropdown,
                               pc = PC_Slider, eof = EOF_Slider)
# Now display the widget
display(InteractivePlot1)

## Improved Widgets with Cartopy and Satellite Images
# Library needed
import cartopy.io.img_tiles as cimgt
# We now define the plot that we will make interactive with our widgets
def eof_pc_widget_dd_HD(data_name, pc, eof):
    ## Create a plot of the EOF and time series 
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
    elif data_name == "run off":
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
    else:
        print("Data is not available")
        return 

    ## Now we simply plot the desired EOF and PC after handling which data the user wants to plot:
    
    # Obtain the first EOF, PC and also the variance explained by this
    eof_c = eofs[eof]             # Shape: (19, 10)
    pc_c = pcs[:, pc]            # Shape: (2089,)
    var_exp = variance_explained[eof] * 100

    # Create the axes and figure 
    fig1, axes = plt.subplots(nrows =2, figsize = (12.75, 7.25),constrained_layout=True)
    ## We will first create the heat map
    mesh = axes[0].pcolormesh(longitudes, latitudes, eof_c , cmap='viridis')
    color_bar = fig1.colorbar(mesh, ax=axes[0], label= "EOF Magnitude")
    axes[0].set_title(f'EOF {eof + 1} Pattern ({var_exp:.1f}% Variance Explained)', fontsize=12.5)
    axes[0].set_xlabel('Longitude')
    axes[0].set_ylabel('Latitude')
    axes[0].grid()

    ## We will now create the time series for the principal component 
    axes[1].plot(pc_c, color = "steelblue", linewidth= 1.25)
    axes[1].set_title(f'PC {pc+1} Time Series', fontsize = 12.5)
    axes[1].set_xlabel("Time step")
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
    ax.set_title(f"EOF{eof + 1} Heatmap with Satellite Background ({var_exp:.1f}% Variance Explained)",fontsize=12.5,) # Title
    ax.set_xlabel("Longitude") # Horizontal axis label
    ax.set_ylabel("Latitude") # Vertical axis label  
    
# Creating sliders, and a dropdown using widgets for the inputs of our new defined function
EOF_Slider = widgets.IntSlider(value=1, min = 0, max=10, step=1, description ="Current EOF") # Default value of 0
PC_Slider = widgets.IntSlider(value=1, min = 0, max=10, step=1, description ="Current PC") # Default value of 0
Data_Dropdown = widgets.Dropdown(
    options=["snow depth", "snow rate", "snow melt", 'temperature', "run off", "total precipitation"],
    value="total precipitation",
    description='Data:',)

# Interactive plot, using the function and all of its inputs (including the sliders)
InteractivePlot1 = interactive(eof_pc_widget_dd_HD, data_name = Data_Dropdown,
                               pc = PC_Slider, eof = EOF_Slider)
# Now display the widget
display(InteractivePlot1)

# End of file