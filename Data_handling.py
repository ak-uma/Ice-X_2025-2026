import rasterio
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from mpl_toolkits.axes_grid1 import make_axes_locatable


def open_data(path):
    "Function that opens the tiff file and removes the NoData values"
    with rasterio.open(path) as src:
        dem_data = src.read(1).astype(float)
        nodata_val = src.nodata

    # NoData handling: We replace NoData values with np.nan for easier processing later
    if nodata_val is not None:
        dem_data[dem_data == nodata_val] = np.nan
    elif -32767.0 in dem_data:
        dem_data[dem_data == -32767.0] = np.nan

    return dem_data

def simple_plot(path, dem_data, clim=None):
    "Plots the simple data from a path file"
    plt.figure(figsize=(4, 3.5))

    im = plt.imshow(dem_data[::10, ::10], cmap='viridis')

    # plt.title(f"{path.name}")
    divider = make_axes_locatable(plt.gca())

    cax = divider.append_axes("right", size="5%", pad =0.1)

    # Optional: Set color scale limits if provided
    if clim is not None:
        plt.clim(clim)
    
    plt.colorbar(im, label='Altitude (m)', cax=cax)

    plt.tight_layout()

    plt.show()


def calculate_plan(dem_data):
    "Calculates the plan correction and returns the untilted image"
    # Creates a grid of X and Y coordinates for each pixel
    Y, X = np.indices(dem_data.shape)

    # Mask to keep only valid pixels (ignore NaN)
    valid_mask = ~np.isnan(dem_data)
    X_valid = X[valid_mask]
    Y_valid = Y[valid_mask]
    Z_valid = dem_data[valid_mask]

    # Create the matrix for the plane equation Z = aX + bY + c
    A = np.c_[X_valid, Y_valid, np.ones_like(X_valid)]

    # Use least squares to find the plane coefficients
    coefficients, _, _, _ = np.linalg.lstsq(A, Z_valid, rcond=None)
    a, b, c = coefficients

    print(f"Plane coefficients: a={a:.6f} (X-axis), b={b:.6f} (Y-axis), c={c:.6f} (constant term)")


    # Recreate the tilted plane across the entire image
    tilted_plane = a * X + b * Y + c

    # Subtract the tilted plane, but add 'c' back to maintain the average altitude of the ice
    dem_tilted = dem_data - tilted_plane + c

    return dem_tilted




def save_correction(dem_corr, path, path_new):
    "Saves the corrected DEM with the same metadata as the original file"

    # Reopen the original file briefly to copy its exact metadata
    with rasterio.open(path) as src:
        meta = src.meta.copy()
        nodata_original = src.nodata

    print("Preparing output with original metadata...")

    # Ensure the corrected array uses the original raster dtype (e.g., float32)
    dem_corr_tilted = dem_corr.astype(meta['dtype'])

    # Replace Python NaN values with the official NoData value for GIS tools
    if nodata_original is not None:
        dem_corr_tilted[np.isnan(dem_corr_tilted)] = nodata_original
    else:
        # If the source had no official NoData value, assign a common default
        meta.update(nodata=-9999.0)
        dem_corr_tilted[np.isnan(dem_corr_tilted)] = -9999.0

    # Write the new file using the copied metadata (**meta expands the dictionary)
    with rasterio.open(path_new, 'w', **meta) as dst:
        dst.write(dem_corr_tilted, 1) # Band 1 stores elevation values

    print(f"Success! Corrected file saved to: {path_new}")



def unbowl(dem_data, order = 4):

    h, w = dem_data.shape

    # Subsample the data to get a manageable number of points for polynomial fitting
    step = 50 # Keep 1 pixel out of 50 (reduces fit data size by ~2500x)

    # Build reduced coordinate and elevation grids
    Y_sub, X_sub = np.mgrid[0:h:step, 0:w:step]
    dem_sub = dem_data[::step, ::step]

    # Remove NaN values from the reduced sample
    valid_mask_sub = ~np.isnan(dem_sub)
    X_valid_sub = X_sub[valid_mask_sub]
    Y_valid_sub = Y_sub[valid_mask_sub]
    Z_valid_sub = dem_sub[valid_mask_sub]

    # Normalize coordinates to keep polynomial terms numerically stable
    X_norm_sub = X_valid_sub / (w - 1)
    Y_norm_sub = Y_valid_sub / (h - 1)

    # Fit a 2D polynomial of the specified order to the valid sample points
    columns = []
    for i in range(order + 1):
        for j in range(order + 1 - i):
            columns.append((X_norm_sub**i) * (Y_norm_sub**j))
    A_valid = np.column_stack(columns)

    # Small system solve: fits in memory comfortably
    coefficients, _, _, _ = np.linalg.lstsq(A_valid, Z_valid_sub, rcond=None)

    print("Polynomial coefficients computed successfully on the sample.")

    # Applies the model to the full grid without blowing up RAM by building it term by term
    # Build full normalized coordinate grids
    Y_full, X_full = np.mgrid[0:h, 0:w]
    X_norm_full = np.float32(X_full / (w - 1))
    Y_norm_full = np.float32(Y_full / (h - 1))

    # Free temporary arrays early to reduce peak memory usage
    del X_full, Y_full, A_valid 

    print("Generating full 2D model...")
    # Accumulate polynomial terms one by one instead of building a huge design matrix
    Bol_2D = np.zeros_like(dem_data, dtype=np.float32)
    col_idx = 0
    for i in range(order +1): # order + 1
        for j in range(order + 1 - i):
            Bol_2D += coefficients[col_idx] * (X_norm_full**i) * (Y_norm_full**j)
            col_idx += 1

    del X_norm_full, Y_norm_full # Free remaining temporary grids

    # DEM correction: Subtract the fitted bowl but add back the average altitude to maintain vertical reference
    mean_altitude = np.nanmean(Z_valid_sub) # Sample mean is sufficient as vertical reference
    unbowled_dem = dem_data - Bol_2D + mean_altitude

    return unbowled_dem



def comparison_plot(dem_data, dem_corr, clim=None):
    "Displays side-by-side comparison of original and corrected DEMs with colorbars"


    # Display with subsampling to avoid freezing matplotlib on large rasters
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(dem_data[::10, ::10], cmap='viridis')
    plt.title('Original DEM')
    divider = make_axes_locatable(plt.gca())
    cax = divider.append_axes("right", size="5%", pad=0.05)

    # Optional: Set color scale limits if provided
    if clim is not None:
        plt.clim(clim)
    plt.colorbar(cax=cax)

    plt.subplot(1, 2, 2)
    plt.imshow(dem_corr[::10, ::10], cmap='viridis')
    plt.title('Corrected DEM')
    divider = make_axes_locatable(plt.gca())
    cax = divider.append_axes("right", size="5%", pad=0.05)
    if clim is not None:
        plt.clim(clim)
    plt.colorbar(cax=cax)
    plt.tight_layout()
    plt.show()

def full_run(path,path_new,clim = None,untilt = True,unbowling = True,unbowl_order = 4,simple_plots = True,comparison = True,save = True):
    "Runs the full workflow: load, correct, save, and compare"

    path = path
    path_new = path_new

    dem_data = open_data(path)

    if simple_plots:
        simple_plot(path, dem_data, clim)

    if untilt:
        dem_data_old = dem_data.copy() # Avoid modifying original data for comparison
        dem_data = calculate_plan(dem_data)

    if comparison:
        comparison_plot(dem_data_old, dem_data, clim)

    if unbowling:
        dem_data_old = dem_data.copy() # Update for next comparison
        dem_data = unbowl(dem_data, order=unbowl_order)

    if comparison:
        comparison_plot(dem_data_old, dem_data, clim)

    if save:
        save_correction(dem_data, path, path_new)



#######
# MAIN
#######


# Define input path
path = Path.cwd() / 'Data' / 'Near ship' / 'Near_ship_DEM_levelled_debowled.tif'
# Define output path from input filename
path_new = str(path).split('.')[0] + "_full_correction.tif"

clim = (-1.91, -1.75) # Scale boundaries parameters for the colorbar (optional, adjust based on your data range)
full_run(path,
         path_new,
         clim=clim,
         untilt=True,
         unbowling=True,
         unbowl_order=4,
         simple_plots=True,
         comparison=True,
         save=True)
