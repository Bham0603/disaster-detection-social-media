import streamlit as st
from app.services.incident_provider import IncidentProvider

@st.cache_resource
def get_cached_provider():
    """
    Returns a cached instance of the IncidentProvider.
    This prevents reloading the CSV and reverse-geocoding on every interaction.
    """
    return IncidentProvider()

@st.cache_data
def load_all_incidents():
    """
    Loads all incidents initially. 
    Uses st.cache_data because it returns a DataFrame.
    """
    provider = get_cached_provider()
    return provider.get_incidents()
    
def get_filtered_incidents(filters):
    """
    Filters the dataset based on dictionary of filters.
    """
    provider = get_cached_provider()
    return provider.search_incidents(filters)
