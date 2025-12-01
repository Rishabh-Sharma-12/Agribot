import os
from langchain_core.tools import tool
import requests
from dotenv import load_dotenv
from geopy.geocoders import Nominatim
from langchain_groq import ChatGroq
from langchain_core.tools import tool,InjectedToolArg
from langchain_core.messages import HumanMessage,ToolMessage

load_dotenv()

def get_weather_by_coords(lat, lon, api_key=None):
    """Fetch weather data from OpenWeatherMap using latitude and longitude."""
    if not api_key:
        api_key = os.getenv("OPEN_WEATHER_API")
    if not api_key:
        raise ValueError("API KEY MISSING")

    base_url = "https://api.openweathermap.org/data/2.5/weather"
    params = {
        "lat": lat,
        "lon": lon,
        "appid": api_key,
        "units": "metric"
    }

    try:
        response = requests.get(base_url, params=params)
        response.raise_for_status()
        data = response.json()

        return {
            "city": data["name"],
            "temp": round(data["main"]["temp"]),
            "condition": data["weather"][0]["main"],
            "description": data["weather"][0]["description"],
            "feels_like": round(data["main"]["feels_like"]),
            "humidity": data["main"]["humidity"],
            "wind_speed": data["wind"]["speed"]
        }

    except requests.RequestException as e:
        print("Error fetching weather:", e)
        return None


def get_current_location():
    """Automatically get your current location (lat, lon) using IP-based geolocation."""
    try:
        response = requests.get("http://ip-api.com/json/")
        response.raise_for_status()
        data = response.json()
        return data.get("lat"), data.get("lon"), data.get("city")
    
    except Exception as e:
        print("Error fetching current location:", e)
        return None, None, None

@tool
def get_weather_for_current_location(dummy :str) -> dict:
    """
    Fetches the current weather for your location automatically.
    Returns a dictionary with temperature, condition, humidity, wind speed, and emoji.
    """
    lat, lon, city = get_current_location()
    if not lat or not lon:
        return {"error": "Could not detect lat/lon"}
    
    weather_data = get_weather_by_coords(lat, lon)
    if weather_data:
        return weather_data
    else:
        return {"error": "Could not fetch weather data"}



# ---------------------------
# Initialize LLM and bind tool
# ---------------------------

def main():
    # Check if API keys are available
    groq_api_key = os.getenv("GROQ_API_KEY")
    weather_api_key = os.getenv("OPEN_WEATHER_API")
    
    if not groq_api_key:
        print("Error: GROQ_API_KEY not found in environment variables")
        return
    
    if not weather_api_key:
        print("Error: OPEN_WEATHER_API not found in environment variables")
        return

    llm = ChatGroq(
        api_key=groq_api_key,
        model_name="llama-3.1-8b-instant",
        temperature=0.3
    )

    llm_with_tools = llm.bind_tools([get_weather_for_current_location])

    # ---------------------------
    # Example usage with proper tool handling
    # ---------------------------

    messages = [
        HumanMessage("What's the current weather here?")
    ]

    try:
        # First AI response (may include tool calls)
        ai_response = llm_with_tools.invoke(messages)
        print("AI Response:", ai_response.content)
        
        # Check if AI wants to use tools
        if ai_response.tool_calls:
            print("\nAI is calling tools:")
            messages.append(ai_response)
            
            # Execute each tool call
            for tool_call in ai_response.tool_calls:
                print(f"Calling tool: {tool_call['name']}")
                
                # Execute the tool
                if tool_call['name'] == 'get_weather_for_current_location':
                    tool_result = get_weather_for_current_location.invoke(tool_call['args'])
                    print(f"Tool result: {tool_result}")
                    
                    # Add tool result to messages
                    messages.append(
                        ToolMessage(
                            content=str(tool_result),
                            tool_call_id=tool_call['id']
                        )
                    )
            
            # Get final AI response with tool results
            final_response = llm_with_tools.invoke(messages)
            print("\nFinal AI Response:", final_response.content)
        
    except Exception as e:
        print(f"Error during execution: {e}")

if __name__ == "__main__":
    main()