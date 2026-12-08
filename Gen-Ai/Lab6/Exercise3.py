
import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage

load_dotenv()

@tool
def temperature_converter(value: float, conversion: str) -> str:
    """
    Convert temperature between Celsius and Fahrenheit.

    conversion:
    - C_to_F: Celsius to Fahrenheit
    - F_to_C: Fahrenheit to Celsius
    """

    if conversion == "C_to_F":
        result = (value * 9/5) + 32
        return f"{value}°C = {result:.2f}°F"

    elif conversion == "F_to_C":
        result = (value - 32) * 5/9
        return f"{value}°F = {result:.2f}°C"

    else:
        raise ValueError("Use C_to_F or F_to_C")

@tool
def distance_converter(value: float, conversion: str) -> str:
    """
    Convert distance between kilometers and miles.

    conversion:
    - km_to_miles: Kilometers to miles
    - miles_to_km: Miles to kilometers
    """

    if conversion == "km_to_miles":
        result = value * 0.621371
        return f"{value} km = {result:.2f} miles"

    elif conversion == "miles_to_km":
        result = value / 0.621371
        return f"{value} miles = {result:.2f} km"

    else:
        raise ValueError("Use km_to_miles or miles_to_km")

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)

tools = [
    temperature_converter,
    distance_converter
]

llm_with_tools = llm.bind_tools(
    tools,
    tool_choice="required"
)

user_query = input("Enter your conversion query: ")

messages = [
    HumanMessage(content=user_query)
]

ai_message = llm_with_tools.invoke(messages)

print("\n========== MODEL SUGGESTED TOOL CALLS ==========")

print(ai_message.tool_calls)

messages.append(ai_message)

print("\n========== MANUAL TOOL EXECUTION ==========")

tool_map = {
    "temperature_converter": temperature_converter,
    "distance_converter": distance_converter
}

for tool_call in ai_message.tool_calls:

    tool_name = tool_call["name"]
    tool_args = tool_call["args"]

    if tool_name in tool_map:

        selected_tool = tool_map[tool_name]

        result = selected_tool.invoke(tool_args)

        print("Selected Tool:", tool_name)
        print("Arguments:", tool_args)
        print("Result:", result)

        messages.append(
            ToolMessage(
                content=str(result),
                tool_call_id=tool_call["id"]
            )
        )

final_response = llm.invoke(messages)

print("\n========== FINAL ANSWER ==========")

print(final_response.content)
