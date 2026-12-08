
import os
import requests

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    ToolMessage
)

load_dotenv()

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)
@tool
def get_weather(city: str) -> dict:
    """
    Get the current temperature and weather conditions
    for a given city using Open-Meteo API.
    """

    # Get city coordinates
    geo_url = "https://geocoding-api.open-meteo.com/v1/search"

    geo_response = requests.get(
        geo_url,
        params={
            "name": city,
            "count": 1,
            "language": "en",
            "format": "json"
        },
        timeout=15
    )

    geo_response.raise_for_status()

    geo_data = geo_response.json()

    if not geo_data.get("results"):
        raise ValueError(f"City not found: {city}")

    location = geo_data["results"][0]

    latitude = location["latitude"]
    longitude = location["longitude"]

    # Fetch current weather
    weather_url = "https://api.open-meteo.com/v1/forecast"

    weather_response = requests.get(
        weather_url,
        params={
            "latitude": latitude,
            "longitude": longitude,
            "current": (
                "temperature_2m,"
                "apparent_temperature,"
                "relative_humidity_2m,"
                "weather_code,"
                "wind_speed_10m"
            ),
            "timezone": "auto"
        },
        timeout=15
    )

    weather_response.raise_for_status()

    weather_data = weather_response.json()
    current = weather_data["current"]

    # Convert weather codes into conditions
    weather_codes = {
        0: "Clear sky",
        1: "Mainly clear",
        2: "Partly cloudy",
        3: "Overcast",
        45: "Fog",
        48: "Depositing rime fog",
        51: "Light drizzle",
        53: "Moderate drizzle",
        55: "Dense drizzle",
        61: "Slight rain",
        63: "Moderate rain",
        65: "Heavy rain",
        71: "Slight snowfall",
        73: "Moderate snowfall",
        75: "Heavy snowfall",
        80: "Slight rain showers",
        81: "Moderate rain showers",
        82: "Violent rain showers",
        95: "Thunderstorm",
        96: "Thunderstorm with hail",
        99: "Thunderstorm with heavy hail"
    }

    code = current["weather_code"]

    conditions = weather_codes.get(
        code,
        "Unknown weather conditions"
    )

    return {
        "city": city,
        "temperature": current["temperature_2m"],
        "apparent_temperature": current["apparent_temperature"],
        "conditions": conditions,
        "humidity": current["relative_humidity_2m"],
        "wind_speed": current["wind_speed_10m"],
        "unit": "Celsius",
        "observation_time": current["time"]
    }

@tool
def recommend_outfit(
    temperature: float,
    conditions: str
) -> str:
    """
    Recommend suitable clothing based on the
    temperature in Celsius and weather conditions.
    """

    conditions_lower = conditions.lower()

    # Rainy weather
    if any(word in conditions_lower for word in
           ["rain", "drizzle", "thunderstorm"]):

        return (
            "Wear a waterproof jacket, quick-dry clothes "
            "and waterproof shoes. Carry an umbrella."
        )

    # Snowy weather
    elif "snow" in conditions_lower:

        return (
            "Wear a warm winter coat, sweater, gloves, "
            "scarf and insulated boots."
        )

    # Foggy weather
    elif "fog" in conditions_lower:

        return (
            "Wear comfortable layered clothing and "
            "a light jacket if needed."
        )

    # Hot weather
    elif temperature >= 30:

        return (
            "Wear lightweight cotton clothes, "
            "a breathable T-shirt, shorts and sandals. "
            "Use sunscreen and sunglasses."
        )

    # Warm weather
    elif temperature >= 24:

        return (
            "Wear a comfortable T-shirt, cotton shirt "
            "or light trousers."
        )

  
    elif temperature >= 18:

        return (
            "Wear a T-shirt with jeans and carry "
            "a light jacket."
        )


    else:

        return (
            "Wear a sweater, warm jacket, full-length "
            "trousers and closed shoes."
        )


user_query = input(
    "What is your weather and outfit question? "
)

messages = [
    SystemMessage(
        content=(
            "You are a weather-based outfit assistant. "
            "Use the available tools in the required order. "
            "Never invent weather information."
        )
    ),
    HumanMessage(content=user_query)
]


weather_llm = llm.bind_tools(
    [get_weather],
    tool_choice="required"
)

first_response = weather_llm.invoke(messages)

print("\n========== FIRST ROUND: WEATHER TOOL CALL ==========")

print(first_response.tool_calls)

messages.append(first_response)


print("\n========== FETCHED WEATHER DATA ==========")

weather_result = None

for tool_call in first_response.tool_calls:

    if tool_call["name"] == "get_weather":

        weather_result = get_weather.invoke(
            tool_call["args"]
        )

        print("Tool Name:", tool_call["name"])
        print("Arguments:", tool_call["args"])
        print("Weather Result:", weather_result)

        messages.append(
            ToolMessage(
                content=str(weather_result),
                tool_call_id=tool_call["id"]
            )
        )

if weather_result is None:
    raise RuntimeError("Weather tool was not executed.")



outfit_llm = llm.bind_tools(
    [recommend_outfit],
    tool_choice="required"
)

# Ask model to reuse exact fetched values
messages.append(
    HumanMessage(
        content=(
            "Now call recommend_outfit using the exact "
            "temperature and conditions returned by get_weather. "
            "Do not change, estimate or invent these values. "
            "Pass temperature in Celsius and conditions exactly "
            "as returned by the weather tool."
        )
    )
)

second_response = outfit_llm.invoke(messages)

print("\n========== SECOND ROUND: OUTFIT TOOL CALL ==========")

print(second_response.tool_calls)

messages.append(second_response)


print("\n========== WEATHER DATA VALIDATION ==========")

outfit_result = None

for tool_call in second_response.tool_calls:

    if tool_call["name"] == "recommend_outfit":

        arguments = tool_call["args"]

        supplied_temperature = arguments["temperature"]
        supplied_conditions = arguments["conditions"]

        temperature_match = (
            abs(
                float(supplied_temperature)
                - float(weather_result["temperature"])
            ) < 0.001
        )

        conditions_match = (
            str(supplied_conditions).strip().lower()
            == str(weather_result["conditions"]).strip().lower()
        )

        print(
            "Fetched Temperature:",
            weather_result["temperature"]
        )

        print(
            "Model Temperature:",
            supplied_temperature
        )

        print(
            "Temperature Match:",
            temperature_match
        )

        print(
            "Fetched Conditions:",
            weather_result["conditions"]
        )

        print(
            "Model Conditions:",
            supplied_conditions
        )

        print(
            "Conditions Match:",
            conditions_match
        )

        if temperature_match and conditions_match:
            print("RESULT: Model correctly reused weather data.")
        else:
            print("RESULT: Model changed or invented weather values.")

        # Execute using the model-supplied arguments
        outfit_result = recommend_outfit.invoke(arguments)

        print("\n========== OUTFIT TOOL RESULT ==========")
        print(outfit_result)

        messages.append(
            ToolMessage(
                content=str(outfit_result),
                tool_call_id=tool_call["id"]
            )
        )

if outfit_result is None:
    raise RuntimeError("Outfit tool was not executed.")


final_response = llm.invoke(messages)

print("\n========== FINAL OUTFIT RECOMMENDATION ==========")

print(final_response.content)
