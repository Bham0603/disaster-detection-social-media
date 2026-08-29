import pandas as pd

def prepare_map_records(df):
    """
    Takes the filtered incidents dataframe and returns:
    1. A dataframe containing only valid, mappable incidents.
    2. The count of mappable incidents.
    3. The count of unmappable incidents.
    4. The mapping coverage percentage.
    """
    if df.empty:
        return pd.DataFrame(), 0, 0, 0.0
        
    # Valid coordinates have both latitude and longitude
    is_mappable = df['latitude'].notna() & df['longitude'].notna()
    
    mappable_df = df[is_mappable].copy()
    
    total = len(df)
    mapped_count = len(mappable_df)
    unmapped_count = total - mapped_count
    coverage = (mapped_count / total) * 100.0 if total > 0 else 0.0
    
    return mappable_df, mapped_count, unmapped_count, coverage
