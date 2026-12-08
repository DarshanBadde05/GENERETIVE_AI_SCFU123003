
import os
import json
import requests

from datetime import date, datetime, timedelta
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_groq import ChatGroq

from langchain_core.prompts import (
    PromptTemplate,
    ChatPromptTemplate
)

from langchain_core.output_parsers import (
    PydanticOutputParser,
    StrOutputParser
)

load_dotenv()

if not os.getenv("Groq_API_KEY"):
    raise ValueError(
        "Groq_API_KEY not found. Please configure .env"
    )


llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

class EventDetails(BaseModel):

    event_type: str = Field(
        description="Type of event, such as wedding, concert or picnic."
    )

    event_date: str = Field(
        description="Planned event date in YYYY-MM-DD format."
    )

    location: str = Field(
        description="City or location where the event will take place."
    )

    indoor_outdoor_preference: str = Field(
        description="Whether the event is indoor, outdoor or flexible."
    )


event_parser = PydanticOutputParser(
    pydantic_object=EventDetails
)

event_prompt = PromptTemplate(
    template="""
You are an expert event information extraction assistant.

Extract the following details from the event description:

1. Event type
2. Planned event date
3. Event location
4. Indoor or outdoor preference

Rules:
- Return the date in YYYY-MM-DD format.
- If the year is not specified, use the current year
  when the date is unambiguous and in the future.
- If a required detail is missing or ambiguous,
  return "unknown" instead of guessing.
- Preference must be indoor, outdoor or flexible
  whenever the information is clear.
- Do not invent information.

Event Description:
{event_description_text}

{format_instructions}
""",
    input_variables=["event_description_text"],
    partial_variables={
        "format_instructions": event_parser.get_format_instructions()
    }
)


chain_step1 = event_prompt | llm | event_parser



class WeatherData(BaseModel):

    temperature: float = Field(
        description="Maximum temperature in Celsius."
    )

    precipitation_chance: int = Field(
        description="Maximum precipitation probability in percentage."
    )

    conditions: str = Field(
        description="Weather conditions, such as sunny, cloudy or rainy."
    )



weather_parser = PydanticOutputParser(
    pydantic_object=WeatherData
)

weather_prompt = PromptTemplate(
    template="""
Prepare a weather API query using these extracted event details.

Location: {location}
Event Date: {event_date}

The API query must use:
- Location for geographical lookup
- Event date for the forecast date
- Daily maximum temperature
- Daily maximum precipitation probability
- Weather condition code

Create a query description for the Open-Meteo API.
""",
    input_variables=["location", "event_date"]
)


def get_weather_condition(code):

    weather_codes = {
        0: "Clear sky",
        1: "Mainly clear",
        2: "Partly cloudy",
        3: "Overcast",
        45: "Foggy",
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
        77: "Snow grains",
        80: "Slight rain showers",
        81: "Moderate rain showers",
        82: "Violent rain showers",
        85: "Slight snow showers",
        86: "Heavy snow showers",
        95: "Thunderstorm",
        96: "Thunderstorm with slight hail",
        99: "Thunderstorm with heavy hail"
    }

    return weather_codes.get(code, "Unknown conditions")

def get_coordinates(location):

    url = "https://geocoding-api.open-meteo.com/v1/search"

    params = {
        "name": location,
        "count": 1,
        "language": "en",
        "format": "json"
    }

    response = requests.get(
        url,
        params=params,
        timeout=20
    )

    response.raise_for_status()

    data = response.json()

    if not data.get("results"):
        raise ValueError(
            f"Location not found: {location}"
        )

    place = data["results"][0]

    return (
        place["latitude"],
        place["longitude"]
    )

def get_weather_data(event_details):

    location = event_details.location
    event_date = event_details.event_date

    if location.strip().lower() == "unknown":
        raise ValueError(
            "Event location is missing or unknown."
        )

    if event_date.strip().lower() == "unknown":
        raise ValueError(
            "Event date is missing or unknown."
        )

    try:
        selected_date = date.fromisoformat(event_date)
    except ValueError:
        raise ValueError(
            "Invalid event date. Expected YYYY-MM-DD."
        )


    today = date.today()
    last_forecast_date = today + timedelta(days=15)

    if selected_date < today or selected_date > last_forecast_date:
        raise ValueError(
            f"Forecast is available from {today} "
            f"to {last_forecast_date}. "
            "Choose an event date within this range."
        )

    # Format the API query using PromptTemplate

    weather_query = weather_prompt.format(
        location=location,
        event_date=event_date
    )

    print("\nWeather API Query:")
    print(weather_query)


    latitude, longitude = get_coordinates(location)


    url = "https://api.open-meteo.com/v1/forecast"

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "daily": [
            "temperature_2m_max",
            "precipitation_probability_max",
            "weather_code"
        ],
        "start_date": event_date,
        "end_date": event_date,
        "timezone": "auto"
    }

    response = requests.get(
        url,
        params=params,
        timeout=30
    )

    response.raise_for_status()

    api_data = response.json()

    daily_data = api_data.get("daily", {})

    if not daily_data.get("time"):
        raise ValueError(
            "Weather information is unavailable for this date."
        )


    temperature = daily_data[
        "temperature_2m_max"
    ][0]

    precipitation = daily_data[
        "precipitation_probability_max"
    ][0]

    weather_code = daily_data[
        "weather_code"
    ][0]

    if temperature is None or precipitation is None or weather_code is None:
        raise ValueError(
            "Weather API returned incomplete weather information."
        )

    normalized_weather = {
        "temperature": float(temperature),
        "precipitation_chance": int(precipitation),
        "conditions": get_weather_condition(
            int(weather_code)
        )
    }


    structured_weather = weather_parser.parse(
        json.dumps(normalized_weather)
    )

    return structured_weather


recommendation_prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        """
You are a professional event planning assistant.

Your responsibility is to help event organizers
make decisions based on event details and actual weather data.

You must recommend one of the following:

1. PROCEED AS PLANNED
2. RESCHEDULE
3. MOVE INDOORS

Instructions:
- Consider the event type.
- Consider the event date and location.
- Consider indoor or outdoor preference.
- Carefully evaluate temperature, rain probability
  and weather conditions.
- Heavy rain, thunderstorms or severe weather
  are important safety concerns for outdoor events.
- Light rain may be manageable with suitable arrangements.
- For indoor events, do not recommend moving indoors again.
- If the weather is safe, recommend proceeding.
- If information is uncertain, clearly mention the uncertainty.
- Explain your recommendation in simple language.
- Do not invent weather information.
- Give practical advice to the organizer.
"""
    ),

    (
        "human",
        """
EVENT DETAILS:

Event Type: {event_type}
Event Date: {event_date}
Location: {location}
Indoor/Outdoor Preference: {indoor_outdoor_preference}

WEATHER DETAILS:

Maximum Temperature: {temperature} °C
Precipitation Chance: {precipitation_chance}%
Weather Conditions: {conditions}

Based on the above information, provide:

1. Final Recommendation
2. Reason for the Recommendation
3. Practical Suggestions for the Organizer

Keep the response clear and helpful.
"""
    )

])


recommendation_parser = StrOutputParser()

chain_step3 = (
    recommendation_prompt
    | llm
    | recommendation_parser
)


def run_pipeline(event_description_text):

    print("\n" + "=" * 60)
    print("OUTDOOR EVENT WEATHER RECOMMENDATION PIPELINE")
    print("=" * 60)

 
    print("\nSTEP 1: EVENT DETAILS EXTRACTION")

    event_result = chain_step1.invoke({
        "event_description_text": event_description_text
    })

    print("\nStructured Event Details:")

    print(event_result.model_dump_json(indent=4))

 

    print("\nSTEP 2: WEATHER API INTEGRATION")

    weather_result = get_weather_data(
        event_result
    )

    print("\nStructured Weather Data:")

    print(weather_result.model_dump_json(indent=4))



    print("\nSTEP 3: EVENT RECOMMENDATION")

    # Pass only structured event and weather data

    recommendation_result = chain_step3.invoke({

        **event_result.model_dump(),

        **weather_result.model_dump()

    })

    print("\nFinal Event Recommendation:")

    print(recommendation_result)

    final_result = {

        "event_details": event_result.model_dump(),

        "weather_data": weather_result.model_dump(),

        "recommendation": recommendation_result

    }

    return final_result

if __name__ == "__main__":

    print("\n")
    print("*" * 60)
    print(" OUTDOOR EVENT WEATHER PLANNING SYSTEM ")
    print("*" * 60)

    print("\nDescribe your event.")
    print("Type END on a new line when finished.\n")

    event_lines = []

    while True:

        line = input()

        if line.strip().upper() == "END":
            break

        event_lines.append(line)

    event_description_text = "\n".join(
        event_lines
    ).strip()

    if not event_description_text:

        print("\nError: Event description cannot be empty.")

    else:

        try:

            final_output = run_pipeline(
                event_description_text
            )

            print("\n" + "=" * 60)
            print("PIPELINE COMPLETED SUCCESSFULLY")
            print("=" * 60)

        except requests.exceptions.RequestException as error:

            print("\nWeather API connection error:")
            print(error)

        except Exception as error:

            print("\nAn error occurred:")
            print(error)
