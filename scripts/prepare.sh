#!/bin/bash

# Boiler Plant Fault Detection Data Preparation Script

set -e

# Change to the data directory where we want to store the downloaded files
cd "$(dirname "$0")/../data"

# Base URL for LBNL Fault Detection and Diagnosis datasets
prefix="https://fdddata.lbl.gov/data/"

echo "📥 Downloading LBNL Boiler Plant FDD datasets..."

# Download boiler plant simulation data
for plant in Boiler
do
    slug="LBNL_FDD_Data_Sets_${plant}_Plant"
    url="${prefix}/Simulated_${slug}/${slug}.zip"
    echo "  Downloading ${slug}.zip..."
    wget --timestamping "$url"
done

echo "📦 Extracting and processing datasets..."

# Extract and process the downloaded data
for plant in Boiler
do
    zip_file="LBNL_FDD_Data_Sets_${plant}_Plant.zip"
    destination="$(echo "${plant}" | tr '[:upper:]' '[:lower:]')"
    
    echo "  Extracting ${zip_file} to ${destination}/"
    # Extract CSV files from zip, flattening directory structure (-j flag)
    unzip -d "${destination}" -j "${zip_file}"
    
    # Create directory for downsampled data (every 60th sample)
    mkdir -p "${destination}60"
    
    echo "  Downsampling to 60-minute intervals..."
    # Process each CSV file to create 60-minute interval samples
    for f in "${destination}/"*.csv
    do
        # Keep header (NR==1) and every 60th data point starting from row 2
        awk 'NR==1 || (NR % 60 == 2)' "${f}" > "${destination}60/${f##*/}"
    done
done

echo "✅ Data preparation completed!"
echo "   - Full datasets available in: data/boiler/"
echo "   - Downsampled (60min) data in: data/boiler60/"
