from src.agents.data_collector import DataCollectorAgent
from dotenv import load_dotenv
import os

load_dotenv()

if __name__ == "__main__":
    # Get credentials from environment
    api_token = os.getenv("APPFOLLOW_API_TOKEN")
    ext_id = os.getenv("APP_EXT_ID")  # e.g., 'in.swiggy.android'
    
    if not api_token or not ext_id:
        print("Error: Please set APPFOLLOW_API_TOKEN and APP_EXT_ID in your .env file")
        exit(1)
    
    # Initialize agent with new API
    agent = DataCollectorAgent(
        api_token=api_token,
        ext_id=ext_id,
        store="gp",  # Google Play
        out_dir="data/raw"
    )
    
    # Collect from June 1, 2024 to June 8, 2024
    agent.collect_range("2024-08-16", "2025-08-20")