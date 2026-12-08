
import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage
)

load_dotenv()

@tool
def get_flight_cost(origin: str, destination: str) -> dict:
    """
    Estimate round-trip flight cost for one person
    between an origin and destination city.
    """

    # Sample estimated round-trip fares in INR
    flight_prices = {
        ("delhi", "goa"): 8500,
        ("mumbai", "goa"): 5000,
        ("pune", "goa"): 4500,
        ("delhi", "mumbai"): 6500,
        ("mumbai", "delhi"): 6500
    }

    route = (origin.lower().strip(), destination.lower().strip())

    cost = flight_prices.get(route)

    # Handle reverse routes
    if cost is None:
        cost = flight_prices.get((route[1], route[0]), 7000)

    return {
        "origin": origin,
        "destination": destination,
        "flight_type": "Round trip",
        "estimated_flight_cost": cost,
        "currency": "INR"
    }

@tool
def get_hotel_cost(city: str, nights: int) -> dict:
    """
    Estimate hotel accommodation cost based on
    destination city and number of nights.
    """

    # Sample hotel price per night in INR
    hotel_prices = {
        "goa": 2500,
        "mumbai": 3000,
        "delhi": 2800,
        "pune": 2200,
        "bangalore": 3000,
        "jaipur": 2000
    }

    nightly_rate = hotel_prices.get(
        city.lower().strip(),
        2500
    )

    total_cost = nightly_rate * nights

    return {
        "city": city,
        "nights": nights,
        "price_per_night": nightly_rate,
        "total_hotel_cost": total_cost,
        "currency": "INR"
    }

@tool
def get_food_budget(city: str, days: int) -> dict:
    """
    Estimate food expenses based on destination
    city and number of travel days.
    """

    # Sample daily food budget in INR
    food_prices = {
        "goa": 800,
        "mumbai": 1000,
        "delhi": 900,
        "pune": 750,
        "bangalore": 900,
        "jaipur": 700
    }

    daily_budget = food_prices.get(
        city.lower().strip(),
        800
    )

    total_food_cost = daily_budget * days

    return {
        "city": city,
        "days": days,
        "food_budget_per_day": daily_budget,
        "total_food_cost": total_food_cost,
        "currency": "INR"
    }

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)


tools = [
    get_flight_cost,
    get_hotel_cost,
    get_food_budget
]

llm_with_tools = llm.bind_tools(
    tools,
    tool_choice="required"
)

user_query = input(
    "Enter your trip planning query: "
)

messages = [
    SystemMessage(
        content=(
            "You are a trip cost estimation assistant. "
            "For every trip cost question, you MUST call all "
            "three available tools exactly once: "
            "get_flight_cost, get_hotel_cost and get_food_budget. "
            "Use the correct origin, destination and city. "
            "Hotel nights must match the user's requested nights. "
            "For food days, use nights + 1 when the user describes "
            "a complete trip with arrival and departure days. "
            "Do not invent tool results or calculate prices yourself. "
            "Use only the results returned by the tools."
        )
    ),
    HumanMessage(content=user_query)
]

ai_message = llm_with_tools.invoke(messages)

print("\n========== MODEL SUGGESTED TOOL CALLS ==========")

for call in ai_message.tool_calls:
    print("Tool Name:", call["name"])
    print("Arguments:", call["args"])
    print("------------------------------------")

messages.append(ai_message)

tool_map = {
    "get_flight_cost": get_flight_cost,
    "get_hotel_cost": get_hotel_cost,
    "get_food_budget": get_food_budget
}


print("\n========== MANUAL TOOL EXECUTION ==========")

executed_tools = []

for tool_call in ai_message.tool_calls:

    tool_name = tool_call["name"]
    tool_args = tool_call["args"]

    if tool_name in tool_map:

        selected_tool = tool_map[tool_name]

        result = selected_tool.invoke(tool_args)

        executed_tools.append(tool_name)

        print("\nTool:", tool_name)
        print("Arguments:", tool_args)
        print("Result:", result)

        # Feed each tool result back to Groq
        messages.append(
            ToolMessage(
                content=str(result),
                tool_call_id=tool_call["id"]
            )
        )

required_tools = {
    "get_flight_cost",
    "get_hotel_cost",
    "get_food_budget"
}

print("\n========== TOOL EXECUTION VALIDATION ==========")

if (
    len(executed_tools) == 3
    and set(executed_tools) == required_tools
):
    print("SUCCESS: All three tools were executed.")
else:
    missing_tools = required_tools - set(executed_tools)
    print("WARNING: Some tools were not executed:", missing_tools)


if set(executed_tools) == required_tools:

    final_response = llm.invoke(messages)

    print("\n========== FINAL TRIP COST ESTIMATE ==========")

    print(final_response.content)

else:
    print(
        "\nCannot provide a complete trip estimate "
        "because one or more tools were not executed."
    )
