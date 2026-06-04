import folium
import numpy as np
from sklearn.cluster import DBSCAN
from folium.plugins import HeatMap
import geopandas as gpd
from sklearn.cluster import HDBSCAN
from shapely.geometry import Polygon, MultiPoint

def apply_heatmap(m, gdf):
    """ Extracts point coordinates and appends an interactive Heatmap layer to the map. """
    # Ensure data is points and not empty
    if not gdf.empty and gdf.geometry.iloc[0].geom_type in ['Point', 'MultiPoint']:
        # Extract lat/lon pairs for the heatmap engine
        heat_data = [[row.geometry.y, row.geometry.x] for idx, row in gdf.iterrows()]
        
        # Inject HeatMap plugin into the current map object
        HeatMap(
            data=heat_data,
            radius=25,       # Adjust blur radius
            blur=15,         # Adjust smoothness of clusters
            max_zoom=13      # Zoom level where points reach maximum intensity
        ).add_to(m)
        
    return m



"""
-------------------BUFFERING / PROXIMITY----------------------------------
"""

def apply_buffer(m, gdf, buffer_distance_km):
    """Generates a buffer around point features."""
    if not gdf.empty and gdf.geometry.iloc[0].geom_type in ['Point', 'MultiPoint']:
        # 1. Temporarily project to a metric CRS (e.g., UTM Zone 36S for Eswatini: EPSG:32736) 
        # to calculate distance accurately in meters rather than degrees.
        gdf_metric = gdf.to_crs(epsg=32736)
        
        # 2. Create the buffer (distance converted from km to meters)
        gdf_metric['geometry'] = gdf_metric.geometry.buffer(buffer_distance_km * 1000)
        
        # 3. Project back to Web Mercator for visualization
        gdf_buffer_wgs84 = gdf_metric.to_crs(epsg=4326)
        
        # 4. Add the buffer polygons to the map
        import folium
        folium.GeoJson(
            gdf_buffer_wgs84,
            style_function=lambda x: {
                'fillColor': '#ff7800',
                'color': '#ff7800',
                'weight': 1,
                'fillOpacity': 0.3
            },
            name=f"{buffer_distance_km}km Buffer"
        ).add_to(m)
        
    return m


"""
-------------------------------DBSCAN--------------------------------------------------
"""

def apply_dbscan_clustering(m, gdf, eps_km=5, min_samples=3):
    """Clusters points using the DBSCAN algorithm based on geographic distance."""
    if not gdf.empty and gdf.geometry.iloc[0].geom_type in ['Point', 'MultiPoint']:
        # Extract coordinates
        coords = np.array([[row.geometry.y, row.geometry.x] for idx, row in gdf.iterrows()])
        
        # Convert kms to radians for use with the Haversine metric
        kms_per_radian = 6371.0088
        epsilon = eps_km / kms_per_radian
        
        # Compute DBSCAN
        db = DBSCAN(eps=epsilon, min_samples=min_samples, algorithm='ball_tree', metric='haversine').fit(np.radians(coords))
        cluster_labels = db.labels_
        
        # Create a unique color palette for clusters
        colors = ['#red', '#blue', '#green', '#purple', '#orange', '#darkred', '#beige']
        
        # Add points back to map with cluster-specific colors
        for idx, row in gdf.iterrows():
            label = cluster_labels[idx]
            # Outliers get gray, clusters cycle through the color palette
            marker_color = 'gray' if label == -1 else colors[label % len(colors)]
            
            folium.CircleMarker(
                location=[row.geometry.y, row.geometry.x],
                radius=6,
                color=marker_color,
                fill=True,
                fill_opacity=0.8,
                popup=f"Cluster: {label if label != -1 else 'Noise (Outlier)'}"
            ).add_to(m)
            
    return m


def apply_spatial_vector_ellipse(m, gdf):
    """
    Calculates and displays a 1-Standard Deviational Ellipse for 'Local' vs 'Imported' cases
    to show the geographical direction, orientation, and dispersion of malaria risk.
    """
    if gdf.empty or 'Review' not in gdf.columns:
        return m

    # Unique colors for the tracking ellipses
    colors = {'local': '#d9534f', 'imported': '#f0ad4e'}
    
    for category, group in gdf.groupby(gdf['Review'].astype(str).str.lower()):
        if len(group) < 3:  # Need at least 3 points to build a spatial variance footprint
            continue
            
        # Extract coordinate matrices
        X = group.geometry.x.values
        Y = group.geometry.y.values
        
        # Spatial Mean Centers
        mean_x, mean_y = np.mean(X), np.mean(Y)
        
        # Center the coordinates
        x_prime, y_prime = X - mean_x, Y - mean_y
        
        # Calculate standard deviational components
        x_prime_sq, y_prime_sq = x_prime**2, y_prime**2
        xy_prime = x_prime * y_prime
        
        sum_x_sq = np.sum(x_prime_sq)
        sum_y_sq = np.sum(y_prime_sq)
        sum_xy = np.sum(xy_prime)
        
        # Core orientation angle calculation formula
        num = (sum_x_sq - sum_y_sq) + np.sqrt((sum_x_sq - sum_y_sq)**2 + 4 * (sum_xy)**2)
        den = 2 * sum_xy
        
        if den != 0:
            theta = np.arctan(num / den)
        else:
            theta = 0
            
        # Standard deviations along transformed axes
        sin_t, cos_t = np.sin(theta), np.cos(theta)
        sig_x = np.sqrt(2 * np.sum((x_prime * cos_t - y_prime * sin_t)**2) / len(group))
        sig_y = np.sqrt(2 * np.sum((x_prime * sin_t + y_prime * cos_t)**2) / len(group))
        
        # Construct geometry coordinates for rendering the ellipse ring
        t = np.linspace(0, 2 * np.pi, 100)
        ellipse_x = mean_x + sig_x * np.cos(t) * cos_t - sig_y * np.sin(t) * sin_t
        ellipse_y = mean_y + sig_x * np.cos(t) * sin_t + sig_y * np.sin(t) * cos_t
        
        ellipse_poly = Polygon(zip(ellipse_x, ellipse_y))
        color = colors.get(category, '#3388ff')
        
        # Add to the folium map canvas
        folium.GeoJson(
            gpd.GeoDataFrame(geometry=[ellipse_poly], crs="EPSG:4326"),
            style_function=lambda x, c=color: {
                'fillColor': c, 'color': c, 'weight': 2, 'fillOpacity': 0.15
            },
            name=f"Transmission Vector Profile: {category.upper()}"
        ).add_to(m)
        
        # Drop a marker on the Spatial Mean Center
        folium.CircleMarker(
            location=[mean_y, mean_x],
            radius=6,
            color=color,
            fill=True,
            fill_color='#ffffff',
            popup=f"Spatial Center of {category.upper()} Cases"
        ).add_to(m)
        
    return m


def apply_hdbscan_transmission_clusters(m, gdf):
    """
    Utilizes advanced HDBSCAN unsupervised ML to automatically discover multi-density
    outbreak epicenters while filtering out isolated background surveillance noise.
    """
    if gdf.empty or len(gdf) < 5:
        return m

    # Extract coordinates directly for machine learning space array
    coords = np.column_stack((gdf.geometry.x, gdf.geometry.y))
    
    # Run HDBSCAN (converting approximate km distances to decimal degrees safely: ~111km per degree)
    # min_cluster_size=3 tells the AI that 3 cases in close spatial proxy constitute an active transmission link
    clusterer = HDBSCAN(min_cluster_size=3, metric='euclidean')
    labels = clusterer.fit_predict(coords)
    
    unique_labels = set(labels)
    
    # Setup color palette using basic folium hex identifiers
    colors = ['#e74c3c', '#9b59b6', '#3498db', '#1abc9c', '#2ecc71', '#f1c40f']
    
    for cluster_id in unique_labels:
        if cluster_id == -1:
            # -1 represents Spatial Noise/Isolated cases - plot them with small un-highlighted points
            noise_idx = np.where(labels == -1)[0]
            for idx in noise_idx:
                row = gdf.iloc[idx]
                folium.CircleMarker(
                    location=[row.geometry.y, row.geometry.x],
                    radius=2, color='#7f8c8d', fill=True, fill_color='#7f8c8d', fill_opacity=0.4,
                    popup="Isolated Case (Surveillance Noise)"
                ).add_to(m)
            continue
            
        # Isolate coordinates belonging to this designated cluster
        cluster_idx = np.where(labels == cluster_id)[0]
        cluster_points = gdf.iloc[cluster_idx]
        
        color = colors[cluster_id % len(colors)]
        
        # Build an encompassing boundary area (Convex Hull boundary) around the epicenter
        if len(cluster_points) >= 3:
            pts = MultiPoint(cluster_points.geometry.tolist())
            hull = pts.convex_hull
            
            folium.GeoJson(
                gpd.GeoDataFrame(geometry=[hull], crs="EPSG:4326"),
                style_function=lambda x, c=color: {
                    'fillColor': c, 'color': c, 'weight': 1, 'fillOpacity': 0.25
                },
                name=f"Outbreak Epicenter Cluster {cluster_id}"
            ).add_to(m)
            
        # Draw the underlying core points of the epidemic cluster
        for _, row in cluster_points.iterrows():
            folium.CircleMarker(
                location=[row.geometry.y, row.geometry.x],
                radius=5, color=color, fill=True, fill_color=color, fill_opacity=0.8,
                popup=f"Cluster {cluster_id} - Origin: {row.get('review', 'Unknown')}"
            ).add_to(m)
            
    return m


