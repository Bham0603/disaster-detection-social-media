import streamlit as st
import pandas as pd

def render_details_panel(incident_data):
    """
    Renders a detailed view for a single incident (a pandas Series or dict-like object).
    """
    if incident_data is None or incident_data.empty:
        st.info("Select an incident to view details.")
        return
        
    st.subheader(f"Incident {incident_data.get('incident_id', 'N/A')}")
    st.markdown(f"**Event:** {incident_data.get('disaster_event', 'Unknown')}")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Severity", str(incident_data.get('severity_level', 'N/A')).title(), f"{incident_data.get('severity_score', 0):.1f} / 100")
    col2.metric("Urgency", str(incident_data.get('urgency_level', 'N/A')).title(), f"{incident_data.get('urgency_score', 0):.1f} / 100")
    col3.metric("Post Count", int(incident_data.get('post_count', 0)))
    
    st.markdown("---")
    st.markdown("#### Geographic Information")
    loc = incident_data.get('primary_location', 'Unknown')
    country = incident_data.get('country', 'Unknown')
    region = incident_data.get('region', 'Unknown')
    st.write(f"**Primary Location:** {loc}")
    st.write(f"**Country/Region:** {country} / {region}")
    
    if pd.notna(incident_data.get('latitude')) and pd.notna(incident_data.get('longitude')):
        st.write(f"**Coordinates:** {incident_data['latitude']:.4f}, {incident_data['longitude']:.4f}")
    else:
        st.write("**Coordinates:** Not automatically resolved.")
        
    st.markdown("---")
    st.markdown("#### Evidence & Representation")
    st.info(f"**Representative Post:**\n\n\"{incident_data.get('representative_text', 'No text available')}\"")
    
    st.write(f"**Confidence:** {incident_data.get('confidence', 0.0):.2f}")
    st.write(f"**Humanitarian Category:** {incident_data.get('humanitarian_category', 'Unknown')}")
    
    st.markdown("""
    **Why this incident was classified this way:**
    The severity and urgency scores are derived from the 90th percentile of all supporting posts within this cluster. 
    The representative post was selected based on semantic centrality and informativeness confidence.
    """)
