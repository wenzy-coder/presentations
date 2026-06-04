import streamlit as st
import geopandas as gpd
import tempfile
import os
import zipfile

@st.cache_data(show_spinner="Parsing geospatial data...")
def load_geospatial_data(uploaded_file):
    """ Reads uploaded zipped Shapefile into a GeoDataFrame."""
    if uploaded_file.name.lower().endswith('.zip'):
        with tempfile.TemporaryDirectory() as tmpdir:
            with zipfile.ZipFile(uploaded_file, 'r') as zip_ref:
                zip_ref.extractall(tmpdir)
            
            shp_files = []
            for root, dirs, files in os.walk(tmpdir):
                for f in files:
                    if f.lower().endswith('.shp'):
                        shp_files.append(os.path.join(root, f))
            
            if not shp_files:
                st.error("No .shp file found inside the zip archive.")
                return None
            
            gdf = gpd.read_file(shp_files[0])
            
            # Clean timestamps for JSON serialization
            for col in gdf.columns:
                if gdf[col].dtype == 'datetime64[ns]' or 'datetime' in str(gdf[col].dtype):
                    gdf[col] = gdf[col].dt.strftime('%Y-%m-%d %H:%M:%S')
                elif gdf[col].apply(lambda x: x.__class__.__name__ == 'Timestamp').any():
                    gdf[col] = gdf[col].astype(str)
                    
            return gdf
    else:
        st.error("Please upload a zipped (.zip) Shapefile.")
        return None