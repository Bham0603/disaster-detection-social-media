import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

def render_charts(df):
    if df.empty:
        st.warning("No data available for charts.")
        return
        
    col1, col2 = st.columns(2)
    
    with col1:
        # Severity Distribution
        sev_counts = df['severity_level'].value_counts().reset_index()
        sev_counts.columns = ['Severity', 'Count']
        fig_sev = px.pie(sev_counts, values='Count', names='Severity', title='Incidents by Severity', 
                         color='Severity', color_discrete_map={'high':'red', 'moderate':'orange', 'low':'green'})
        st.plotly_chart(fig_sev, use_container_width=True)
        
        # Disaster Events
        event_counts = df['disaster_event'].value_counts().reset_index().head(10)
        event_counts.columns = ['Event', 'Count']
        fig_event = px.bar(event_counts, x='Event', y='Count', title='Top 10 Disaster Events')
        st.plotly_chart(fig_event, use_container_width=True)
        
    with col2:
        # Urgency Distribution
        urg_counts = df['urgency_level'].value_counts().reset_index()
        urg_counts.columns = ['Urgency', 'Count']
        fig_urg = px.pie(urg_counts, values='Count', names='Urgency', title='Incidents by Urgency',
                         color='Urgency', color_discrete_map={'emergency':'red', 'important':'orange', 'normal':'green'})
        st.plotly_chart(fig_urg, use_container_width=True)
        
        # Severity vs Urgency Scatter
        fig_scatter = px.scatter(df, x='severity_score', y='urgency_score', color='severity_level',
                                 size='post_count', hover_name='disaster_event', hover_data=['primary_location'],
                                 title='Severity vs Urgency',
                                 color_discrete_map={'high':'red', 'moderate':'orange', 'low':'green'})
        st.plotly_chart(fig_scatter, use_container_width=True)
