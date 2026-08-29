import streamlit as st
import yaml
import pandas as pd
from app.data_loader import load_all_incidents, get_filtered_incidents
from app.services.live_incident_provider import load_live_incidents
from app.map_data import prepare_map_records
from app.components.map_view import render_map
from app.components.charts import render_charts
from app.components.table import render_table
from app.components.details_panel import render_details_panel

# 1. Config Loading
@st.cache_data
def load_config():
    try:
        with open("configs/dashboard.yaml", "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        return {}

def main():
    config = load_config()
    ui_config = config.get('ui', {})
    
    st.set_page_config(
        page_title=ui_config.get('page_title', 'AI Disaster Monitoring'),
        page_icon=ui_config.get('page_icon', '🌍'),
        layout=ui_config.get('layout', 'wide')
    )
    
    # 2. Sidebar Filters & Mode
    st.sidebar.header("Data Source")
    mode = st.sidebar.radio("Mode", ["Offline (Historical)", "Live (SQLite)"])
    
    if mode == "Live (SQLite)":
        st.info("**CURRENT MODE:** Live Social-Media Ingestion. This dashboard displays incidents generated from the live SQLite database.")
        all_df = load_live_incidents()
        
        # Display live provider status (read config)
        config_data = load_config() # Note: actually we need live_ingestion.yaml
        try:
            with open("configs/live_ingestion.yaml", "r") as f:
                live_cfg = yaml.safe_load(f)
            st.sidebar.success(f"Provider: {live_cfg.get('provider', {}).get('default', 'Unknown')}")
        except:
            pass
            
    else:
        st.info("**CURRENT MODE:** Offline Historical Incident Analysis. This dashboard displays incidents from the Phase 11B offline dataset.")
        all_df = load_all_incidents()
        
    st.title("AI Disaster Monitoring & Situational Awareness")
    
    if all_df.empty:
        st.error("No incident data found in the selected source.")
        st.stop()
    
    # 4. Sidebar Filters
    st.sidebar.header("Filters")
    
    search_text = st.sidebar.text_input("Search", placeholder="Location, Event, Keywords, ID...")
    
    severity_options = sorted(all_df['severity_level'].dropna().unique().tolist())
    selected_severities = st.sidebar.multiselect("Severity Level", severity_options)
    
    urgency_options = sorted(all_df['urgency_level'].dropna().unique().tolist())
    selected_urgencies = st.sidebar.multiselect("Urgency Level", urgency_options)
    
    event_options = sorted(all_df['disaster_event'].dropna().unique().tolist())
    selected_events = st.sidebar.multiselect("Disaster Event", event_options)
    
    country_options = sorted(all_df['country'].dropna().unique().tolist())
    selected_countries = st.sidebar.multiselect("Country", country_options)
    
    # Get unique categories (handling comma separated strings)
    cat_set = set()
    for c in all_df['humanitarian_category'].dropna():
        for item in c.split(','):
            if item.strip():
                cat_set.add(item.strip())
    category_options = sorted(list(cat_set))
    selected_categories = st.sidebar.multiselect("Humanitarian Category", category_options)
    
    min_confidence = st.sidebar.slider("Min Confidence", 0.0, 1.0, 0.0, 0.05)
    min_post_count = st.sidebar.slider("Min Post Count", 1, int(all_df['post_count'].max()), 1)
    
    filters = {
        'search_text': search_text,
        'severity_levels': selected_severities,
        'urgency_levels': selected_urgencies,
        'events': selected_events,
        'countries': selected_countries,
        'categories': selected_categories,
        'min_confidence': min_confidence,
        'min_post_count': min_post_count
    }
    
    filtered_df = all_df.copy()
    
    if search_text:
        filtered_df = filtered_df[
            filtered_df['representative_post'].str.contains(search_text, case=False, na=False) |
            filtered_df['primary_location'].str.contains(search_text, case=False, na=False) |
            filtered_df['disaster_event'].str.contains(search_text, case=False, na=False)
        ]
        
    if selected_severities:
        filtered_df = filtered_df[filtered_df['severity_level'].isin(selected_severities)]
    if selected_urgencies:
        filtered_df = filtered_df[filtered_df['urgency_level'].isin(selected_urgencies)]
    if selected_events:
        filtered_df = filtered_df[filtered_df['disaster_event'].isin(selected_events)]
    if selected_countries:
        filtered_df = filtered_df[filtered_df['country'].isin(selected_countries)]
    if selected_categories:
        # Check if any of the selected categories are in the string
        filtered_df = filtered_df[
            filtered_df['humanitarian_category'].apply(
                lambda x: any(c in str(x) for c in selected_categories) if pd.notna(x) else False
            )
        ]
        
    if 'confidence' in filtered_df.columns:
        filtered_df = filtered_df[filtered_df['confidence'] >= min_confidence]
        
    if 'post_count' in filtered_df.columns:
        filtered_df = filtered_df[filtered_df['post_count'] >= min_post_count]
    
    # 5. Top Metrics
    st.markdown("### Top Metrics")
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Incidents", len(filtered_df))
    col2.metric("High Severity", len(filtered_df[filtered_df['severity_level'] == 'high']))
    col3.metric("Emergency Urgency", len(filtered_df[filtered_df['urgency_level'] == 'emergency']))
    col4.metric("Locations Detected", filtered_df['primary_location'].nunique())
    col5.metric("Supporting Posts", int(filtered_df['post_count'].sum()))
    
    # 6. Map Section
    st.markdown("### Disaster Map")
    mappable_df, mapped_count, unmapped_count, coverage = prepare_map_records(filtered_df)
    st.caption(f"Mapping Coverage: {coverage:.1f}% ({mapped_count} mapped, {unmapped_count} unmapped)")
    
    map_data = render_map(mappable_df, config)
    
    # Handle Map Clicks for Details
    clicked_incident = None
    if map_data and map_data.get("last_object_clicked"):
        # Find closest incident by coords (folium returns lat/lng of click)
        lat = map_data["last_object_clicked"]["lat"]
        lng = map_data["last_object_clicked"]["lng"]
        # Due to float precision, we find the exact match from mappable_df
        # In practice, tooltips already show the ID, but to sync with details panel:
        match = mappable_df[
            (round(mappable_df['latitude'], 4) == round(lat, 4)) & 
            (round(mappable_df['longitude'], 4) == round(lng, 4))
        ]
        if not match.empty:
            clicked_incident = match.iloc[0]
    
    # 7. Details Panel
    st.markdown("### Incident Details")
    if clicked_incident is not None:
        render_details_panel(clicked_incident)
    else:
        st.info("Click a marker on the map to view incident details, or select from the table below (Not implemented natively via Streamlit table clicks yet; use map).")
    
    # 8. Charts
    st.markdown("### Summary Visualizations")
    render_charts(filtered_df)

    # 9. Table and Export
    st.markdown("### Incident Data Table")
    render_table(filtered_df)
    
    csv = filtered_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Download filtered data as CSV",
        data=csv,
        file_name='filtered_incidents.csv',
        mime='text/csv',
    )

if __name__ == "__main__":
    main()
