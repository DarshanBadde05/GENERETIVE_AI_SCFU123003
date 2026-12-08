
import os
import json
from datetime import date

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage
)
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError(
        "GROQ_API_KEY not found. Add it to your .env file."
    )

RESTAURANTS = {
    "La Pino'z Italian": {
        "cuisine": "Italian",
        "city": "Pune",
        "rating": 4.2,
        "open_days": [
            "Monday", "Tuesday", "Wednesday",
            "Thursday", "Friday", "Saturday", "Sunday"
        ],
        "cost_for_two": 900
    },

    "Little Italy": {
        "cuisine": "Italian",
        "city": "Pune",
        "rating": 4.4,
        "open_days": [
            "Monday", "Tuesday", "Wednesday",
            "Thursday", "Friday", "Saturday", "Sunday"
        ],
        "cost_for_two": 1600
    },

    "Toscano": {
        "cuisine": "Italian",
        "city": "Pune",
        "rating": 4.5,
        "open_days": [
            "Monday", "Tuesday", "Wednesday",
            "Thursday", "Friday", "Saturday", "Sunday"
        ],
        "cost_for_two": 2000
    },

    "Spice Factory": {
        "cuisine": "Indian",
        "city": "Pune",
        "rating": 4.1,
        "open_days": [
            "Monday", "Tuesday", "Wednesday",
            "Thursday", "Friday", "Saturday", "Sunday"
        ],
        "cost_for_two": 800
    },

    "Sassy Spoon": {
        "cuisine": "Continental",
        "city": "Pune",
        "rating": 4.3,
        "open_days": [
            "Monday", "Tuesday", "Wednesday",
            "Thursday", "Friday", "Saturday", "Sunday"
        ],
        "cost_for_two": 1500
    }
}
@tool
def find_restaurants(cuisine: str, city: str) -> list:
    """
    Find restaurants matching a cuisine and city.
    Returns a list of matching restaurant names.
    """

    matching_restaurants = []

    for name, details in RESTAURANTS.items():

        if (
            details["cuisine"].lower() == cuisine.lower()
            and details["city"].lower() == city.lower()
        ):
            matching_restaurants.append(name)

    return matching_restaurants
@tool
def get_restaurant_rating(restaurant_name: str) -> dict:
    """
    Get the rating out of 5 for a restaurant.
    """

    restaurant = RESTAURANTS.get(restaurant_name)

    if restaurant is None:
        return {
            "restaurant": restaurant_name,
            "error": "Restaurant not found."
        }

    return {
        "restaurant": restaurant_name,
        "rating": restaurant["rating"],
        "out_of": 5
    }
@tool
def check_restaurant_open(
    restaurant_name: str,
    day: str
) -> dict:
    """
    Check whether a restaurant is open on a particular day.
    """

    restaurant = RESTAURANTS.get(restaurant_name)

    if restaurant is None:
        return {
            "restaurant": restaurant_name,
            "error": "Restaurant not found."
        }

    is_open = day.capitalize() in restaurant["open_days"]

    return {
        "restaurant": restaurant_name,
        "day": day,
        "is_open": is_open,
        "message": (
            f"{restaurant_name} is open on {day}."
            if is_open
            else f"{restaurant_name} is closed on {day}."
        )
    }
@tool
def estimate_cost_for_two(restaurant_name: str) -> dict:
    """
    Estimate the approximate meal cost for two people in INR.
    """

    restaurant = RESTAURANTS.get(restaurant_name)

    if restaurant is None:
        return {
            "restaurant": restaurant_name,
            "error": "Restaurant not found."
        }

    return {
        "restaurant": restaurant_name,
        "estimated_cost_for_two": restaurant["cost_for_two"],
        "currency": "INR"
    }

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    api_key=api_key
)

tools = [
    find_restaurants,
    get_restaurant_rating,
    check_restaurant_open,
    estimate_cost_for_two
]

tool_map = {
    tool.name: tool
    for tool in tools
}

llm_with_tools = llm.bind_tools(
    tools,
    tool_choice="required"
)

today = date.today().strftime("%A")

user_query = (
    f"Suggest a good Italian restaurant in Pune that is "
    f"open today ({today}). Find matching restaurants, "
    f"check their ratings, and estimate the cost for two. "
    f"Compare the options and recommend a good choice."
)

print("\nUSER QUERY:")
print(user_query)

messages = [
    SystemMessage(
        content=(
            "You are a restaurant recommendation assistant. "
            "Use the available tools to answer the user's request. "
            "First find matching restaurants. Then use the other "
            "tools as needed to check ratings, opening status, "
            "and cost for two. For a complete comparison, check "
            "these details for the matching restaurants. "
            "Do not invent restaurant names, ratings, opening "
            "information, or prices. Use only tool results."
        )
    ),
    HumanMessage(content=user_query)
]

ai_message = llm_with_tools.invoke(messages)

print("\n" + "=" * 60)
print("MODEL SUGGESTED TOOL CALLS")
print("=" * 60)

print(
    json.dumps(
        ai_message.tool_calls,
        indent=2
    )
)

if not ai_message.tool_calls:
    raise RuntimeError("The model did not suggest any tool calls.")

messages.append(ai_message)

print("\n" + "=" * 60)
print("MANUALLY EXECUTING TOOLS")
print("=" * 60)

for tool_call in ai_message.tool_calls:

    tool_name = tool_call["name"]
    tool_args = tool_call["args"]
    tool_id = tool_call["id"]

    print(f"\nExecuting: {tool_name}")
    print("Arguments:", tool_args)

    if tool_name not in tool_map:
        raise ValueError(f"Unknown tool: {tool_name}")

    # Manually execute the selected tool
    result = tool_map[tool_name].invoke(tool_args)

    print("Result:", result)

    # Send the result back to the model
    messages.append(
        ToolMessage(
            content=json.dumps(result),
            tool_call_id=tool_id
        )
    )

print("\n" + "=" * 60)
print("FINAL RESTAURANT RECOMMENDATION")
print("=" * 60)

final_answer = llm.invoke(messages)

print(final_answer.content)

print("\n" + "=" * 60)
print("TOOL USAGE SUMMARY")
print("=" * 60)

used_tools = [
    call["name"]
    for call in ai_message.tool_calls
]

for tool_name in used_tools:
    print(f"Called: {tool_name}")

print("\nTotal tool calls:", len(ai_message.tool_calls))

print("\nExercise 10 completed successfully!")
