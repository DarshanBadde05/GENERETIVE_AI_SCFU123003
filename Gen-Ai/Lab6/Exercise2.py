
import os
from dotenv import load_dotenv

from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain.tools import StructuredTool
from langchain_core.messages import HumanMessage, ToolMessage

load_dotenv()


class EMIInput(BaseModel):
    principal: float = Field(
        gt=0,
        description="Loan principal amount in rupees. Must be positive."
    )

    annual_rate: float = Field(
        ge=0,
        le=30,
        description="Annual interest rate in percentage, between 0 and 30."
    )

    tenure_months: int = Field(
        gt=0,
        description="Loan tenure in months. Must be positive."
    )

def calculate_emi(
    principal: float,
    annual_rate: float,
    tenure_months: int
):
    """Calculate monthly loan EMI."""

    monthly_rate = annual_rate / (12 * 100)

    # Handle zero interest rate
    if monthly_rate == 0:
        emi = principal / tenure_months
    else:
        emi = (
            principal
            * monthly_rate
            * (1 + monthly_rate) ** tenure_months
            / ((1 + monthly_rate) ** tenure_months - 1)
        )

    total_payment = emi * tenure_months
    total_interest = total_payment - principal

    return {
        "principal": principal,
        "annual_rate": annual_rate,
        "tenure_months": tenure_months,
        "monthly_emi": round(emi, 2),
        "total_payment": round(total_payment, 2),
        "total_interest": round(total_interest, 2)
    }

emi_tool = StructuredTool.from_function(
    func=calculate_emi,
    name="emi_calculator",
    description=(
        "Calculate monthly loan EMI using principal, "
        "annual interest rate and tenure in months."
    ),
    args_schema=EMIInput
)


llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)

llm_with_tools = llm.bind_tools(
    [emi_tool],
    tool_choice="required"
)


user_query = input("Enter your loan query: ")

messages = [
    HumanMessage(content=user_query)
]


ai_message = llm_with_tools.invoke(messages)

print("\n========== MODEL SUGGESTED TOOL CALLS ==========")

print(ai_message.tool_calls)

messages.append(ai_message)

print("\n========== MANUAL TOOL EXECUTION ==========")

for tool_call in ai_message.tool_calls:

    if tool_call["name"] == "emi_calculator":

        result = emi_tool.invoke(tool_call["args"])

        print("Tool Name:", tool_call["name"])
        print("Tool Arguments:", tool_call["args"])
        print("Tool Result:", result)

        messages.append(
            ToolMessage(
                content=str(result),
                tool_call_id=tool_call["id"]
            )
        )

final_response = llm.invoke(messages)

print("\n========== FINAL NATURAL LANGUAGE ANSWER ==========")

print(final_response.content)
