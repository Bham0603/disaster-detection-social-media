import streamlit as st

def render_table(df):
    if df.empty:
        st.info("No incidents to display.")
        return
        
    display_cols = [
        'incident_id', 'disaster_event', 'primary_location', 'country', 'region',
        'severity_level', 'urgency_level', 'post_count', 'confidence', 'humanitarian_category'
    ]
    
    # Only keep columns that exist in df
    cols = [c for c in display_cols if c in df.columns]
    
    st.dataframe(
        df[cols],
        use_container_width=True,
        hide_index=True
    )
