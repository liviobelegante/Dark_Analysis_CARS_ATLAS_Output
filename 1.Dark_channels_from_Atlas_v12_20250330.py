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
output_folder = "plots/dark"
maximum_detection_range_an = 100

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
    
    # Select a specific height (e.g., 1000 m)
    target_height = 1000  # in meters
    target_index = np.argmin(np.abs(range_axis - target_height))  # Find the closest index

    # Select altitude range for averaging (100 m to 20000 m)
    avg_min_height = 100
    avg_max_height = 20000
    avg_min_index = np.argmin(np.abs(range_axis - avg_min_height))
    avg_max_index = np.argmin(np.abs(range_axis - avg_max_height))


    # Process each channel
    for channel_idx, (channel_label, detected_wavelength, channel_id) in enumerate(zip(channel_labels, detected_wavelength_values, channel_ids)):
        # Extract data for the current channel
        channel_data = raw_data[:, channel_idx, :]  # Shape: [60 profiles x 16380 points]
        
        # Compute statistics
        mean_profile = np.mean(channel_data, axis=0)
        std_profile = np.std(channel_data, axis=0)
        min_profile = np.min(channel_data, axis=0)
        max_profile = np.max(channel_data, axis=0)
        cv_profile = std_profile / mean_profile * 100 # Coefficient of Variation
        
        # Evolution of signal at the target height
        profile_evolution = channel_data[:, target_index]  # Shape: [60 profiles]

        # Calculate statistics for the 1000 m profile
        profile_1000m_min = np.min(profile_evolution)
        profile_1000m_max = np.max(profile_evolution)
        profile_1000m_mean = np.mean(profile_evolution)

        # Calculate statistics for the averaged profile (100 m to 4000 m)
        avg_profile = mean_profile[avg_min_index:avg_max_index]
        avg_profile_min = np.min(avg_profile)
        avg_profile_max = np.max(avg_profile)
        avg_profile_mean = np.mean(avg_profile)

        # === Plot Dark Signal Profile with Shading ===
        plt.figure(figsize=(16, 5))
        plt.plot(range_axis, mean_profile, label='Mean Profile', color='b')
        plt.fill_between(range_axis, mean_profile - std_profile, mean_profile + std_profile, color='b', alpha=0.3, label='± Std Deviation')
        plt.fill_between(range_axis, min_profile, max_profile, color='gray', alpha=0.2, label='Raw Signal Range')
        
        plt.title(f"Dark Signal Profile - {detected_wavelength} {channel_label}, {station_id}, {lidar_name}\n{start_date}", fontsize=16)
        plt.xlabel("Altitude (m)", fontsize=14)
        plt.ylabel("Signal Intensity [AN:mV / PC:counts]", fontsize=14)
        plt.grid()
        plt.legend(fontsize=12)
        plt.tick_params(axis='both', which='major', labelsize=12)
        
        # Display statistics in the plot
        stats_text = (
            f"Standard deviation at 1000 bins:\n"
            f"STD: {std_profile[1000]:.6f}"
            #f"Relative Std deviation at 1000 bins [%]:\n"
            #f"R_STD: {R_STD:.6f}\n"
            #f"Relative Std deviation at 1000 bins rel. to 100mV AN range [%]:\n"
            #f"R_STD_T: {R_STD_T:.6f}"
            )
        # Format text to be in the lower-right corner with a white background and 50% transparency
        plt.text(
            0.99, 0.62,  # x, y coordinates in axis-relative units (lower-right corner)
            stats_text,
            transform=plt.gca().transAxes,  # Use axis-relative coordinates
            fontsize=12,
            verticalalignment='bottom',
            horizontalalignment='right',  # Align to the lower-right corner
            bbox=dict(facecolor='white', alpha=0.5, boxstyle="round,pad=0.3")  # 50% transparency, rounded box
        )

        
        
        # Save the plot
        single_plot_filename = f"{start_date}_{station_id}_{channel_id}_{lidar_name}_{detected_wavelength}nm_{channel_label}_Dark_Profile.png"
        single_plot_path = os.path.join(output_folder, single_plot_filename)
        plt.savefig(single_plot_path)
        plt.close()
        print(f"Saved plot for {channel_label} ({detected_wavelength} nm) at {single_plot_path}")

        # === Combined Subplots ===
        fig, axs = plt.subplots(3, 1, figsize=(16, 15), constrained_layout=True)

        # Top Plot: Mean Profile with Variability (±Std Deviation)
        axs[0].plot(range_axis, mean_profile, label='Mean Profile', color='b')
        axs[0].fill_between(range_axis, mean_profile - std_profile, mean_profile + std_profile, color='b', alpha=0.3, label='± Std Deviation')
        axs[0].fill_between(range_axis, min_profile, max_profile, color='gray', alpha=0.2, label='Raw Signal Range')
        axs[0].set_title(f"Dark Signal Profile - {detected_wavelength} {channel_label}, {station_id}, {lidar_name}\n{start_date}", fontsize=16)
        axs[0].set_xlabel("Altitude [m]", fontsize=14)
        axs[0].set_ylabel("Signal Intensity [AN:mV / PC:counts]", fontsize=14)
        axs[0].grid()
        axs[0].legend(fontsize=12)
        axs[0].tick_params(axis='both', which='major', labelsize=12)

        stats_text = (
            f"Standard deviation at 1000 bins:\n"
            f"STD: {std_profile[1000]:.6f}"
            #f"Relative Std deviation at 1000 bins [%]:\n"
            #f"R_STD: {R_STD:.6f}\n"
            #f"Relative Std deviation at 1000 bins rel. to 100mV AN range [%]:\n"
            #f"R_STD_T: {R_STD_T:.6f}"
            )
        axs[0].text(0.81, 0.73, stats_text, transform=axs[0].transAxes, fontsize=12, verticalalignment='top', bbox=dict(facecolor='white', alpha=0.8))

        # Middle Plot: Coefficient of Variation (CV)
        axs[1].plot(range_axis, cv_profile, label='Coefficient of Variation (CV)', color='g')
        axs[1].set_title("Coefficient of Variation (CV) (variability in the dark signal relative to the mean in %)", fontsize=16)
        axs[1].set_xlabel("Altitude [m]", fontsize=14)
        axs[1].set_ylabel("CV [%]", fontsize=14)
        axs[1].grid()
        axs[1].legend(fontsize=12)
        axs[1].tick_params(axis='both', which='major', labelsize=12)

        # Lower Plot: Evolution of Mean Signal at 1000 m
        axs[2].plot(np.arange(channel_data.shape[0]), profile_evolution, label=f'Mean Signal at {target_height} m', color='m')
        axs[2].set_title(f"Evolution of Mean Signal at {target_height} m", fontsize=16)
        axs[2].set_xlabel("Profile Index", fontsize=14)
        axs[2].set_ylabel("Signal Intensity [AN:mV / PC:counts]", fontsize=14)
        axs[2].grid()
        axs[2].legend(fontsize=12)
        axs[2].tick_params(axis='both', which='major', labelsize=12)

        # Display statistics in the plot
        stats_text = (
        f"1000 m:\n"
        f"Min: {profile_1000m_min:.2f}, Max: {profile_1000m_max:.2f}, Mean: {profile_1000m_mean:.2f}\n\n"
        f"100-4000 m Averaged Profile:\n"
        f"Min: {avg_profile_min:.2f}, Max: {avg_profile_max:.2f}, Mean: {avg_profile_mean:.2f}"
    )
        axs[2].text(0.02, 0.95, stats_text, transform=axs[2].transAxes, fontsize=12, verticalalignment='top', bbox=dict(facecolor='white', alpha=0.8))

        # Save the combined plot
        combined_plot_filename = f"{start_date}_{station_id}_{channel_id}_{lidar_name}_{detected_wavelength}nm_{channel_label}_Dark_Profile_Stats.png"
        combined_plot_path = os.path.join(output_folder, combined_plot_filename)
        plt.savefig(combined_plot_path)
        plt.close()
        print(f"Saved combined plot for {channel_label} ({detected_wavelength} nm) at {combined_plot_path}")

