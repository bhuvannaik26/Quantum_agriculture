import pandas as pd
import numpy as np
from datetime import datetime

def generate_hyderabad_soil_data(num_samples=100):
    """
    Generate realistic soil data for Hyderabad/Telangana region
    Based on published ICAR & FAO soil reports for this region
    """
    np.random.seed(42)
    
    data = {
        # pH: Hyderabad soils slightly acidic to neutral
        "phh2o": np.random.uniform(6.2, 7.5, num_samples).round(2),
        
        # Nitrogen: low to medium in Telangana red soils
        "nitrogen": np.random.uniform(0.8, 2.1, num_samples).round(2),
        
        # Soil Organic Carbon
        "soc": np.random.uniform(3.5, 12.0, num_samples).round(2),
        
        # Clay content (%)
        "clay": np.random.uniform(20.0, 45.0, num_samples).round(2),
        
        # Sand content (%)
        "sand": np.random.uniform(30.0, 55.0, num_samples).round(2),
        
        # Silt content (%)
        "silt": np.random.uniform(10.0, 25.0, num_samples).round(2),
        
        # Bulk density
        "bdod": np.random.uniform(1.2, 1.8, num_samples).round(2),
        
        # Cation exchange capacity
        "cec": np.random.uniform(8.0, 25.0, num_samples).round(2),
        
        # Moisture (%)
        "moisture": np.random.uniform(15.0, 45.0, num_samples).round(2),
        
        # Location
        "latitude": np.random.uniform(17.2, 17.6, num_samples).round(4),
        "longitude": np.random.uniform(78.3, 78.7, num_samples).round(4),
        
        "timestamp": datetime.now().strftime("%Y-%m-%d")
    }
    
    df = pd.DataFrame(data)
    
    # Normalize clay+sand+silt to add up to 100%
    total = df["clay"] + df["sand"] + df["silt"]
    df["clay"] = (df["clay"] / total * 100).round(2)
    df["sand"] = (df["sand"] / total * 100).round(2)
    df["silt"] = (df["silt"] / total * 100).round(2)
    
    return df

def get_soil_summary(df):
    """Get single row summary (mean values) for model input"""
    summary = df.mean(numeric_only=True).to_dict()
    summary["timestamp"] = datetime.now().strftime("%Y-%m-%d")
    return summary

def save_soil_data(num_samples=100):
    print("🪱 Generating realistic Hyderabad soil dataset...")
    
    df = generate_hyderabad_soil_data(num_samples)
    
    # Save full dataset
    df.to_csv("data/soil_weather/soil_data_full.csv", index=False)
    print("✅ Full soil data saved → data/soil_weather/soil_data_full.csv")
    
    # Save summary
    summary = get_soil_summary(df)
    summary_df = pd.DataFrame([summary])
    summary_df.to_csv("data/soil_weather/soil_summary.csv", index=False)
    print("✅ Soil summary saved → data/soil_weather/soil_summary.csv")
    
    # Print results
    print("\n📊 Soil Properties Summary (Hyderabad Region):")
    print(f"   pH:              {df['phh2o'].mean():.2f}")
    print(f"   Nitrogen:        {df['nitrogen'].mean():.2f} g/kg")
    print(f"   Organic Carbon:  {df['soc'].mean():.2f} g/kg")
    print(f"   Clay:            {df['clay'].mean():.2f} %")
    print(f"   Sand:            {df['sand'].mean():.2f} %")
    print(f"   Silt:            {df['silt'].mean():.2f} %")
    print(f"   Bulk Density:    {df['bdod'].mean():.2f} g/cm³")
    print(f"   CEC:             {df['cec'].mean():.2f} cmol/kg")
    print(f"   Moisture:        {df['moisture'].mean():.2f} %")
    print(f"\n   Total samples:   {len(df)}")
    
    return df, summary

if __name__ == "__main__":
    df, summary = save_soil_data(num_samples=100)
    print("\n🪱 Soil data setup complete!")