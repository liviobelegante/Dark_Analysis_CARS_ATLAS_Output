"""
The Coefficient of Variation (CV) is a statistical measure that represents the relative variability of a dataset. It is calculated as the ratio of the standard deviation to the mean:
​

What does the CV tell you?
Relative Measure of Variability:

The CV expresses the variability of the data relative to the mean. This allows for the comparison of variability across datasets with different units or scales.
For instance, a high CV indicates that the data points are more spread out relative to the mean, while a low CV indicates that the data points are clustered more tightly around the mean.
Comparison Across Different Datasets:

Because the CV normalizes the standard deviation by the mean, it allows for comparison of variability between datasets with different units or magnitudes. For example, you could use CV to compare the variability in signal intensity for different wavelengths (355 nm, 532 nm, etc.) or profiles across different altitudes.
Insight into Precision and Stability:

A high CV indicates high relative variability, meaning that the signal intensity (or whatever variable you are measuring) fluctuates significantly in comparison to its average. This could be due to noise, measurement errors, or physical variability in the atmosphere.
A low CV means the measurements are relatively stable and consistent compared to the mean, suggesting that the system is more precise and less affected by noise or fluctuations.
Unitless:

Since CV is a ratio of the standard deviation to the mean, it is unitless, making it especially useful for comparing datasets that have different units of measurement (such as intensity in different channels or altitudes in different lidar profiles).
How to interpret CV:
CV = 0: No variability in the data (i.e., all values are the same).
CV < 1: Low relative variability (data points are relatively close to the mean).
CV = 1: Standard deviation is equal to the mean, indicating moderate variability.
CV > 1: High relative variability (data points are widely spread out relative to the mean).
In the context of lidar measurements:
If you are looking at the CV of signal intensity across multiple profiles or channels, a high CV might indicate that the measurements have significant variability, possibly due to noise, changing atmospheric conditions, or instrumental errors.
A low CV suggests that the lidar measurements are stable and consistent, which is desirable for high-precision atmospheric measurements, as it indicates that the signal is not fluctuating much relative to the expected values.


The Coefficient of Variation (CV) is unitless because it is a relative measure of variability.

Units of CV
CV is defined as: 𝐶𝑉=𝜎/𝜇×100%

where:

σ = standard deviation of the data (same unit as signal intensity, e.g., mV or MHz).

μ = mean of the data (same unit as signal intensity, e.g., mV or MHz).
Since both σ and μ have the same units, they cancel out, making CV a dimensionless ratio expressed as a percentage (%).

Relative to What?
The CV expresses how much the standard deviation deviates relative to the mean value.
It is particularly useful for comparing variability between different wavelengths, channels, or altitudes because it is independent of the absolute scale of measurement.
For example:

CV = 5% means that the standard deviation is 5% of the mean signal intensity at that altitude/channel.
CV = 20% means that the fluctuations are relatively larger compared to the mean value.



"""
import os
import glob
from netCDF4 import Dataset
import numpy as np
import matplotlib.pyplot as plt

# Define the input and output folders
input_folder = "netcdf/converter"
output_folder = "plots/dark/background_subtraction_range"

maximum_detection_range_an = 100

# Limit altitude axis
max_altitude = 61400  # Desired max altitude
min_altitude = 56000  # min altitude



# Ensure the output folder exists
os.makedirs(output_folder, exist_ok=True)

# Find a file matching the pattern *_drk_*.nc
file_pattern = os.path.join(input_folder, "*_drk_*.nc")
nc_files = glob.glob(file_pattern)

# Check if any files are found
if not nc_files:
    print(f"No files found matching the pattern: {file_pattern}")
    exit()

# Process the first file found
file_path = nc_files[0]
print(f"Processing file: {file_path}")

# Open the NetCDF file
with Dataset(file_path, 'r') as ds:
    # Extract metadata
    start_date = getattr(ds, 'RawData_Start_Date', 'Unknown_Date')
    station_id = getattr(ds, 'Station_ID', 'Unknown_ID')
    lidar_name = getattr(ds, 'Lidar_Name', 'Unknown_Lidar')
    detected_wavelength_values = ds.variables['Detected_Wavelength'][:]
    channel_labels = ds.variables['atlas_channel_label'][:]
    channel_labels = [label.tobytes().decode('utf-8').strip() for label in channel_labels]
    channel_ids = ds.variables['channel_ID'][:]
    
    # Extract the raw lidar data
    if 'Raw_Lidar_Data' not in ds.variables:
        print("Error: 'Raw_Lidar_Data' variable not found in the file.")
        exit()
    raw_data = ds.variables['Raw_Lidar_Data'][:]  # Shape: [60 profiles x 17 channels x 16380 points]

    # Extract the range resolution
    if 'Raw_Data_Range_Resolution' in ds.variables:
        range_resolution = ds.variables['Raw_Data_Range_Resolution'][:]
        range_resolution_value = range_resolution[0]
    else:
        print("Error: 'Raw_Data_Range_Resolution' not found.")
        exit()

    # Generate the range axis
    num_points = raw_data.shape[2]
    range_axis = np.arange(num_points) * range_resolution_value
    bin_axis = np.arange(num_points)  # Bin numbers

    # Process each channel
    for channel_idx, (channel_label, detected_wavelength, channel_id) in enumerate(zip(channel_labels, detected_wavelength_values, channel_ids)):
        # Extract data for the current channel
        channel_data = raw_data[:, channel_idx, :]  # Shape: [60 profiles x 16380 points]
        
        # Compute statistics
        mean_profile = np.mean(channel_data, axis=0)
        std_profile = np.std(channel_data, axis=0)
        min_profile = np.min(channel_data, axis=0)
        max_profile = np.max(channel_data, axis=0)
        
        
        
        # === Plot Dark Signal Profile with Dual X-Axes ===
        fig, ax1 = plt.subplots(figsize=(16, 4))
        ax2 = ax1.twiny()  # Create a second x-axis

        ax1.plot(range_axis, mean_profile, label='Mean Profile', color='b')
        ax1.fill_between(range_axis, mean_profile - std_profile, mean_profile + std_profile, color='b', alpha=0.3, label='± Std Deviation')
        ax1.fill_between(range_axis, min_profile, max_profile, color='gray', alpha=0.2, label='Raw Signal Range')

        ax1.set_title(f"Dark Signal Profile - {detected_wavelength} nm {channel_label}\n{station_id}, {lidar_name}, {start_date}", fontsize=16, pad=20)
        ax1.set_xlabel("Altitude (m)", fontsize=14)
        ax1.set_ylabel("Signal Intensity", fontsize=14)
        ax1.grid()
        ax1.legend(fontsize=12)
        ax1.tick_params(axis='both', which='major', labelsize=12)


        max_closest_bin = int(max_altitude // range_resolution_value)  # Convert altitude to bin index
        min_closest_bin = int(min_altitude // range_resolution_value)


        # limit altitude axes
        ax1.set_xlim(min_altitude, max_altitude)

        # Limit bin axis
        ax2.set_xlim(min_closest_bin, max_closest_bin)  # Ensure bin axis is scaled correctly


        # Configure second x-axis ticks and labels
        bin_ticks = np.linspace(min_closest_bin, max_closest_bin, num=len(ax1.get_xticks()))  # Match bin ticks with altitude ticks
        ax2.set_xticks(bin_ticks)
        ax2.set_xticklabels([f"{int(b)}" for b in bin_ticks])  # Ensure integer bin labels
        ax2.set_xlabel("Bins [#]", fontsize=14)
        ax2.tick_params(axis='both', which='major', labelsize=12)

        
        
        # Save the plot
        single_plot_filename = f"{start_date}_{station_id}_{channel_id}_{lidar_name}_{detected_wavelength}nm_{channel_label}_BACKGROUND_RANGE_Dark_Profile.png"
        single_plot_path = os.path.join(output_folder, single_plot_filename)
        plt.savefig(single_plot_path, bbox_inches='tight')
        plt.close()
        print(f"Saved plot for {channel_label} ({detected_wavelength} nm) at {single_plot_path}")


