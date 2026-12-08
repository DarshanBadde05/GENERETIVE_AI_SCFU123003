
import os
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_groq import ChatGroq
from langchain.tools import StructuredTool
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage
)

load_dotenv()

class BMIInput(BaseModel):

    weight_kg: float = Field(
        gt=0,
        description="Weight in kilograms. Must be positive."
    )

    height_cm: float = Field(
        gt=0,
        description="Height in centimeters. Must be positive."
    )

class CaloriesInput(BaseModel):

    weight_kg: float = Field(
        gt=0,
        description="Weight in kilograms."
    )

    height_cm: float = Field(
        gt=0,
        description="Height in centimeters."
    )

    age: int = Field(
        gt=0,
        description="Age in years."
    )

    activity_level: Literal[
        "sedentary",
        "light",
        "moderate",
        "active",
        "very_active"
    ] = Field(
        description="Physical activity level."
    )


def calculate_bmi(weight_kg: float, height_cm: float):
    """
    Calculate Body Mass Index (BMI).
    """

    height_m = height_cm / 100

    bmi = weight_kg / (height_m ** 2)

    if bmi < 18.5:
        category = "Underweight"

    elif bmi < 25:
        category = "Normal weight"

    elif bmi < 30:
        category = "Overweight"

    else:
        category = "Obesity"

    return {
        "weight_kg": weight_kg,
        "height_cm": height_cm,
        "bmi": round(bmi, 2),
        "category": category
    }

def calculate_daily_calories(
    weight_kg: float,
    height_cm: float,
    age: int,
    activity_level: str
):
    """
    Estimate daily maintenance calories using
    a simplified sex-neutral Mifflin-St Jeor
    approximation and activity multiplier.
    """

    activity_multipliers = {
        "sedentary": 1.2,
        "light": 1.375,
        "moderate": 1.55,
        "active": 1.725,
        "very_active": 1.9
    }

    if activity_level not in activity_multipliers:
        raise ValueError("Invalid activity level.")

    # Simplified sex-neutral BMR estimate
    bmr = (
        10 * weight_kg
        + 6.25 * height_cm
        - 5 * age
        - 78
    )

    multiplier = activity_multipliers[activity_level]

    daily_calories = bmr * multiplier

    return {
        "weight_kg": weight_kg,
        "height_cm": height_cm,
        "age": age,
        "activity_level": activity_level,
        "estimated_bmr": round(bmr, 2),
        "activity_multiplier": multiplier,
        "daily_calories": round(daily_calories)
    }


class HealthToolkit:

    def __init__(self):

        self.bmi_tool = StructuredTool.from_function(
            func=calculate_bmi,
            name="calculate_bmi",
            description=(
                "Calculate BMI using weight in kilograms "
                "and height in centimeters. Also returns "
                "the BMI category."
            ),
            args_schema=BMIInput
        )

        self.calories_tool = StructuredTool.from_function(
            func=calculate_daily_calories,
            name="calculate_daily_calories",
            description=(
                "Estimate daily maintenance calorie needs "
                "using weight, height, age and activity level. "
                "Activity level must be sedentary, light, "
                "moderate, active or very_active."
            ),
            args_schema=CaloriesInput
        )

    def get_tools(self):
        """
        Return all health tools as a list.
        """

        return [
            self.bmi_tool,
            self.calories_tool
        ]


health_toolkit = HealthToolkit()

tools = health_toolkit.get_tools()

print("\n========== TOOLKIT TOOL LIST ==========")

for tool in tools:
    print("Tool Name:", tool.name)
    print("Description:", tool.description)
    print("-----------------------------------")

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)


llm_with_tools = llm.bind_tools(
    tools,
    tool_choice="required"
)

user_query = input(
    "\nEnter your health metrics query: "
)

messages = [
    SystemMessage(
        content=(
            "You are a health metrics assistant. "
            "For every complete health metrics query, "
            "you MUST call both tools exactly once: "
            "calculate_bmi and calculate_daily_calories. "
            "Use the same weight and height from the user's "
            "query for both tools. Use the exact age and "
            "activity level supplied by the user. "
            "Never invent missing values."
        )
    ),
    HumanMessage(content=user_query)
]


ai_message = llm_with_tools.invoke(messages)

print("\n========== MODEL SUGGESTED TOOL CALLS ==========")

for call in ai_message.tool_calls:

    print("Tool Name:", call["name"])
    print("Arguments:", call["args"])
    print("-----------------------------------")

messages.append(ai_message)


tool_map = {
    tool.name: tool
    for tool in tools
}


print("\n========== MANUAL TOOL EXECUTION ==========")

executed_tools = []
tool_results = {}

for tool_call in ai_message.tool_calls:

    tool_name = tool_call["name"]
    tool_args = tool_call["args"]

    if tool_name in tool_map:

        selected_tool = tool_map[tool_name]

        result = selected_tool.invoke(tool_args)

        executed_tools.append(tool_name)
        tool_results[tool_name] = result

        print("\nTool Name:", tool_name)
        print("Arguments:", tool_args)
        print("Result:", result)

        messages.append(
            ToolMessage(
                content=str(result),
                tool_call_id=tool_call["id"]
            )
        )


print("\n========== TOOL VALIDATION ==========")

required_tools = {
    "calculate_bmi",
    "calculate_daily_calories"
}

if (
    len(executed_tools) == 2
    and set(executed_tools) == required_tools
):
    print("SUCCESS: Both health tools executed.")

else:
    missing = required_tools - set(executed_tools)
    raise RuntimeError(
        f"Missing tool executions: {missing}"
    )

final_response = llm.invoke(messages)

print("\n========== FINAL HEALTH METRICS ANSWER ==========")

print(final_response.content)
