import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from app.services.incident_provider import IncidentProvider
from app.map_data import prepare_map_records

def run_smoke_test():
    print("Testing dashboard data loading...")
    provider = IncidentProvider()
    df = provider.get_incidents()
    
    if df.empty:
        print("Warning: incident dataset is empty. Are you sure outputs/incident_clusters.csv exists?")
    else:
        print(f"Loaded {len(df)} incidents.")
        
        mappable, mapped, unmapped, cov = prepare_map_records(df)
        print(f"Map ready: {mapped} mapped, {unmapped} unmapped. Coverage: {cov:.1f}%")
        
        print("Smoke test passed.")
        
if __name__ == "__main__":
    run_smoke_test()
