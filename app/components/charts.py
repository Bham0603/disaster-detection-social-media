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
        st.plotly_chart(fig_sev, width='stretch')
        
        # Disaster Events
        event_counts = df['disaster_event'].value_counts().reset_index().head(10)
        event_counts.columns = ['Event', 'Count']
        fig_event = px.bar(event_counts, x='Event', y='Count', title='Top 10 Disaster Events')
        st.plotly_chart(fig_event, width='stretch')
        
    with col2:
        # Urgency Distribution
        urg_counts = df['urgency_level'].value_counts().reset_index()
        urg_counts.columns = ['Urgency', 'Count']
        fig_urg = px.pie(urg_counts, values='Count', names='Urgency', title='Incidents by Urgency',
                         color='Urgency', color_discrete_map={'emergency':'red', 'important':'orange', 'normal':'green'})
        st.plotly_chart(fig_urg, width='stretch')
        
        # Severity vs Urgency Scatter
        # Ensure we only plot rows with valid numeric scores
        if 'severity_score' in df.columns and 'urgency_score' in df.columns:
            scatter_df = df.dropna(subset=['severity_score', 'urgency_score'])
        else:
            scatter_df = pd.DataFrame()
            
        if scatter_df.empty:
            st.info("No numeric scores available for Severity vs Urgency scatter plot.")
        else:
            fig_scatter = px.scatter(scatter_df, x='severity_score', y='urgency_score', color='severity_level',
                                     size='post_count', hover_name='disaster_event', hover_data=['primary_location'],
                                     title='Severity vs Urgency',
                                     color_discrete_map={'high':'red', 'moderate':'orange', 'low':'green'})
            st.plotly_chart(fig_scatter, width='stretch')
