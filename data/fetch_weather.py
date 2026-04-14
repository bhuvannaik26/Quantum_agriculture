import requests
import pandas as pd
from dotenv import load_dotenv
import os
import json
from datetime import datetime

# Load API key from .env
load_dotenv()
API_KEY = os.getenv("OPENWEATHER_API_KEY")

def get_current_weather(city="Hyderabad"):
    """Fetch current weather for a city"""
    url = f"http://api.openweathermap.org/data/2.5/weather"
    
    params = {
        "q": city,
        "appid": API_KEY,
        "units": "metric"  # Celsius
    }
    
    response = requests.get(url, params=params)
    data = response.json()
    
    weather = {
        "city": city,
        "temperature": data["main"]["temp"],
        "humidity": data["main"]["humidity"],
        "rainfall": data.get("rain", {}).get("1h", 0),  # mm in last 1hr
        "description": data["weather"][0]["description"],
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M")
    }
    
    return weather

def get_forecast_weather(city="Hyderabad", days=5):
    """Fetch 5-day forecast for a city"""
    url = f"http://api.openweathermap.org/data/2.5/forecast"
    
    params = {
        "q": city,
        "appid": API_KEY,
        "units": "metric",
        "cnt": days * 8  # 8 readings per day (every 3hrs)
    }
    
    response = requests.get(url, params=params)
    data = response.json()
    
    forecasts = []
    for item in data["list"]:
        forecasts.append({
            "datetime": item["dt_txt"],
            "temperature": item["main"]["temp"],
            "humidity": item["main"]["humidity"],
            "rainfall": item.get("rain", {}).get("3h", 0),
            "description": item["weather"][0]["description"]
        })
    
    return pd.DataFrame(forecasts)

def save_weather_data(city="Hyderabad"):
    """Save weather data to CSV for model use"""
    print(f"📡 Fetching weather for {city}...")
    
    # Current weather
    current = get_current_weather(city)
    print("\n✅ Current Weather:")
    for k, v in current.items():
        print(f"   {k}: {v}")
    
    # 5-day forecast
    forecast_df = get_forecast_weather(city)
    forecast_df.to_csv("data/soil_weather/weather_forecast.csv", index=False)
    print(f"\n✅ 5-day forecast saved → data/soil_weather/weather_forecast.csv")
    print(f"   Total readings: {len(forecast_df)}")
    
    return current, forecast_df

# Run it
if __name__ == "__main__":
    current, forecast = save_weather_data(city="Hyderabad")
    print("\n🌦️ Weather setup complete!")