import streamlit as st
import leafmap.foliumap as leafmap
from streamlit_folium import st_folium
import folium

# Import our modular helper functions cleanly
from data_handler import load_geospatial_data
from analysis import (
    apply_heatmap, 
    apply_buffer, 
    apply_dbscan_clustering, 
    apply_spatial_vector_ellipse, 
    apply_hdbscan_transmission_clusters
)

# 1. Page Configuration (Must be first)
st.set_page_config(layout="wide", page_title="INTERACTIVE PRESENTATIONS")

# -------------------------------------------------------------------------
# 🎨 STABLE STANDARD LAYOUT CSS
# -------------------------------------------------------------------------
st.markdown("""
    <style>
        /* Maximize map space margins cleanly without forcing fixed/absolute overrides */
        .block-container {
            padding-top: 0rem !important;
            padding-bottom: 0rem !important;
            padding-left: 1rem !important;
            padding-right: 1rem !important;
            max-width: 100% !important;
        }
    </style>
""", unsafe_allow_html=True)

# 2. Sidebar Setup - Menu Items
with st.sidebar:
    # Title is back inside the standard layout flow (no floating bugs)
    st.markdown("<h1 style='text-align: center; margin-bottom: 0px; font-size: 1.8rem; color: #31333F; font-family: sans-serif; font-weight: 700;'>D O R O T H Y</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: gray; margin-top: 4px; margin-bottom: 20px; font-size: 0.8rem; font-family: sans-serif; letter-spacing: 1px;'>INTERACTIVE PRESENTATIONS</p>", unsafe_allow_html=True)
    st.markdown("---")
    
    st.header("UPLOAD DATA")
    uploaded_file = st.file_uploader(
        "Choose zipped shapefile", 
        type=["zip"], 
        help="Upload the zipped archive containing your point shapefile components."
    )
    
    st.markdown("---")
    st.header("MAP SETTINGS")
    basemap_options = {
        "OpenStreetMap": "ROADMAP",
        "Esri World Imagery (Satellite)": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        "Google Satellite": "https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
        "Google Hybrid": "https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}"
    }
    selected_basemap_name = st.selectbox("Select Basemap Layer:", list(basemap_options.keys()))
    
    st.markdown("---")
    st.header("ANALYTICS")
    analysis_mode = st.selectbox(
        "Select Analysis Technique:",
        ["Standard Points", "Heatmap", "Proximity Buffer", "DBSCAN Clustering", "Directional Vectors", "HDBSCAN Epidemic Hubs"]
    )

    if analysis_mode == "Proximity Buffer":
        buffer_val = st.slider("Select Clinic Buffer Radius (km):", min_value=1, max_value=50, value=5)
    elif analysis_mode == "DBSCAN Clustering":
        eps_val = st.slider("Max Search Distance (km):", min_value=1, max_value=100, value=10)
        min_pts = st.slider("Minimum Interconnected Cases:", min_value=2, max_value=10, value=3)
    
    st.markdown("---")
    st.header("SESSION CONTROL")
    if st.button("CLEAR CACHE", type="primary"):
        st.cache_data.clear()
        st.rerun()

# 3. Base Map Initialization
ESWATINI_CENTER = [-26.52, 31.46]
DEFAULT_ZOOM = 9
m = leafmap.Map(center=ESWATINI_CENTER, zoom=DEFAULT_ZOOM)

basemap_value = basemap_options[selected_basemap_name]
if basemap_value.startswith("http"):
    m.add_tile_layer(url=basemap_value, name=selected_basemap_name, attribution=selected_basemap_name)
else:
    m.add_basemap(basemap_value)

# 4. Processing and Visualization Core
if uploaded_file is not None:
    gdf = load_geospatial_data(uploaded_file)
    
    if gdf is not None:
        if gdf.crs is None:
            st.sidebar.warning("⚠️ CRS missing. Assuming WGS84 coordinates.")
            gdf.set_crs(epsg=4326, inplace=True)
        else:
            try:
                if gdf.crs != "EPSG:4326":
                    gdf = gdf.to_crs(epsg=4326)
            except Exception:
                gdf.set_crs(epsg=4326, allow_override=True, inplace=True)

        # -------------------------------------------------------------------------
        # 🎛️ Query Panel Nested in Sidebar
        # -------------------------------------------------------------------------
        with st.sidebar:
            st.markdown("---")
            with st.expander("🔍 DATA ATTRIBUTE", expanded=True):
                all_columns = gdf.columns.drop('geometry').tolist()
                selected_col = st.selectbox("Select attribute column to isolate:", all_columns)
                
                unique_vals = sorted(gdf[selected_col].unique().astype(str))
                query_mode = st.radio("Query Mode:", ["Show All Cases", "Filter by Value"])
                
                if query_mode == "Filter by Value":
                    selected_val = st.selectbox(f"Select value:", unique_vals)
                    filtered_gdf = gdf[gdf[selected_col].astype(str) == selected_val]
                else:
                    filtered_gdf = gdf

                st.metric(label="Active Displayed Cases", value=len(filtered_gdf))

        # -------------------------------------------------------------------------
        #  PRESENTATION GRAPHING MODULE
        # -------------------------------------------------------------------------
        with st.sidebar:
            if not filtered_gdf.empty:
                st.markdown("---")
                st.header("INFOGRAPHICS")
                
                if 'Review' in filtered_gdf.columns:
                    st.subheader("Transmission Vector Breakdown")
                    review_counts = filtered_gdf['Review'].value_counts()
                    st.bar_chart(review_counts)

                if 'Inkhundla' in filtered_gdf.columns:
                    st.subheader("Top Risk Constituencies")
                    const_counts = filtered_gdf['Inkhundla'].value_counts().head(5)
                    st.bar_chart(const_counts)

                if 'Nationalit' in filtered_gdf.columns and 'Review' in filtered_gdf.columns:
                    imported_subset = filtered_gdf[filtered_gdf['Review'].astype(str).str.lower() == 'imported']
                    if not imported_subset.empty:
                        st.subheader("Import Sourcing by Nationality")
                        nat_counts = imported_subset['Nationalit'].value_counts().head(5)
                        st.bar_chart(nat_counts)

                with st.expander("📄 View Active Attribute Table"):
                    st.dataframe(filtered_gdf.drop(columns='geometry'), use_container_width=True)

        # -------------------------------------------------------------------------
        # 🗺️ Fix Main Canvas Layer Dispatcher
        # -------------------------------------------------------------------------
        if not filtered_gdf.empty:
            # Anchor map center focus safely onto the data
            m.set_center(lon=filtered_gdf.geometry.centroid.x.mean(), lat=filtered_gdf.geometry.centroid.y.mean(), zoom=10)
            
            # 🛠️ STABILITY FIX: Stripping string-check dependencies. If it's loaded as points, force point routines.
            geom_type = filtered_gdf.geometry.iloc[0].geom_type
            is_point_data = "Point" in geom_type or "MultiPoint" in geom_type

            if is_point_data:
                if analysis_mode == "Heatmap":
                    m = apply_heatmap(m, filtered_gdf)
                elif analysis_mode == "Proximity Buffer":
                    m = apply_buffer(m, filtered_gdf, buffer_val)
                elif analysis_mode == "DBSCAN Clustering":
                    m = apply_dbscan_clustering(m, filtered_gdf, eps_val, min_pts)
                elif analysis_mode == "Directional Vectors":
                    m = apply_spatial_vector_ellipse(m, filtered_gdf)
                elif analysis_mode == "HDBSCAN Epidemic Hubs":
                    m = apply_hdbscan_transmission_clusters(m, filtered_gdf)
                else:
                    # Standard point markers view with robust field handling
                    for _, row in filtered_gdf.iterrows():
                        popup_html = f"""
                        <strong>Facility:</strong> {row.get('hospital', 'N/A')}<br>
                        <strong>Constituency:</strong> {row.get('constituency', 'N/A')}<br>
                        <strong>Local Area:</strong> {row.get('local area', 'N/A')}<br>
                        <strong>Class:</strong> {row.get('review', 'N/A')}<br>
                        <strong>Nationality:</strong> {row.get('nationality', 'N/A')}
                        """
                        folium.Marker(
                            location=[row.geometry.y, row.geometry.x],
                            popup=folium.Popup(popup_html, max_width=300),
                            icon=folium.Icon(color="red", icon="plus", provider="glyphicon")
                        ).add_to(m)
            else:
                m.add_gdf(gdf=filtered_gdf, layer_name="Surveillance Polygons")

        # Renders map cleanly without page shifts
        st_folium(m, height=780, use_container_width=True)
else:
    #st.info("👈 Please upload your Eswatini Malaria dataset (.zip) in the sidebar to activate the epidemiological dashboard panel.")
    st_folium(m, height=850, use_container_width=True)