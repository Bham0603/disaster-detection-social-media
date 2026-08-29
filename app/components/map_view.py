import folium
from streamlit_folium import st_folium
import streamlit as st

def get_marker_color(severity_level, urgency_level):
    """
    Map semantics:
    High severity -> red
    Moderate -> orange
    Low -> lightgreen
    Emergency urgency also bumps priority if needed, but we'll base primary color on severity.
    """
    sev = str(severity_level).lower()
    urg = str(urgency_level).lower()
    
    if sev == 'high' or urg == 'emergency':
        return 'red'
    elif sev == 'moderate':
        return 'orange'
    else:
        return 'lightgreen'

def get_marker_icon(urgency_level):
    urg = str(urgency_level).lower()
    if urg == 'emergency':
        return 'warning'
    return 'info-sign'

def render_map(mappable_df, config):
    """
    Renders the folium map using streamlit-folium.
    """
    map_config = config.get('map', {})
    default_center = map_config.get('default_center', [20.0, 0.0])
    default_zoom = map_config.get('default_zoom', 2)
    
    # Create map
    m = folium.Map(location=default_center, zoom_start=default_zoom, tiles=map_config.get('tiles', 'OpenStreetMap'))
    
    if not mappable_df.empty:
        for idx, row in mappable_df.iterrows():
            color = get_marker_color(row.get('severity_level'), row.get('urgency_level'))
            icon_type = get_marker_icon(row.get('urgency_level'))
            
            # HTML Popup
            popup_html = f"""
            <div style='width: 250px'>
                <h4>Incident {row.get('incident_id', 'N/A')}</h4>
                <b>Event:</b> {row.get('disaster_event', 'Unknown')}<br>
                <b>Location:</b> {row.get('primary_location', 'Unknown')}<br>
                <b>Severity:</b> {str(row.get('severity_level', '')).title()} ({row.get('severity_score', 0):.1f})<br>
                <b>Urgency:</b> {str(row.get('urgency_level', '')).title()} ({row.get('urgency_score', 0):.1f})<br>
                <b>Posts:</b> {row.get('post_count', 0)}<br>
                <b>Confidence:</b> {row.get('confidence', 0):.2f}<br>
            </div>
            """
            
            folium.Marker(
                location=[row['latitude'], row['longitude']],
                popup=folium.Popup(popup_html, max_width=300),
                tooltip=f"Incident {row.get('incident_id', '')} - {row.get('disaster_event', '')}",
                icon=folium.Icon(color=color, icon=icon_type)
            ).add_to(m)
            
    # Render with streamlit-folium
    # We use returned data to allow clicking if we want
    st_data = st_folium(m, width="100%", height=600, returned_objects=["last_object_clicked"])
    return st_data
