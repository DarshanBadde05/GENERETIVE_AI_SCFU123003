
import os
from dotenv import load_dotenv

from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain.tools import StructuredTool
from langchain_core.messages import HumanMessage, ToolMessage

load_dotenv()

class ExpenseInput(BaseModel):

    total_amount: float = Field(
        gt=0,
        description="Total bill amount. Must be greater than zero."
    )

    num_people: int = Field(
        gt=0,
        description="Number of people sharing the bill. Must be positive."
    )

def split_expense(
    total_amount: float,
    num_people: int
):
    """Split total expense equally among people."""

    amount_per_person = total_amount / num_people

    return {
        "total_amount": round(total_amount, 2),
        "num_people": num_people,
        "amount_per_person": round(amount_per_person, 2)
    }

expense_tool = StructuredTool.from_function(
    func=split_expense,
    name="expense_splitter",
    description=(
        "Split a total bill amount equally among "
        "a given number of people and calculate "
        "how much each person owes."
    ),
    args_schema=ExpenseInput
)

print("\n========== MANUAL TOOL EXECUTION ==========")

total_amount = float(
    input("Enter total bill amount: ")
)

num_people = int(
    input("Enter number of people: ")
)

manual_result = expense_tool.invoke({
    "total_amount": total_amount,
    "num_people": num_people
})

print("\nManual Tool Result:")
print(manual_result)

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)

llm_with_tools = llm.bind_tools(
    [expense_tool],
    tool_choice="required"
)

user_query = input(
    "\nEnter your expense splitting query: "
)

messages = [
    HumanMessage(content=user_query)
]


ai_message = llm_with_tools.invoke(messages)

print("\n========== MODEL SUGGESTED TOOL CALLS ==========")

print(ai_message.tool_calls)

messages.append(ai_message)

print("\n========== BOUND FLOW TOOL EXECUTION ==========")

bound_result = None

for tool_call in ai_message.tool_calls:

    if tool_call["name"] == "expense_splitter":

        print("Tool Name:", tool_call["name"])
        print("Arguments:", tool_call["args"])

        bound_result = expense_tool.invoke(
            tool_call["args"]
        )

        print("\nBound Flow Tool Result:")
        print(bound_result)

        messages.append(
            ToolMessage(
                content=str(bound_result),
                tool_call_id=tool_call["id"]
            )
        )

print("\n========== RESULT COMPARISON ==========")

if bound_result is not None:

    if manual_result == bound_result:

        print("Manual Result:", manual_result)
        print("Bound Flow Result:", bound_result)

        print("\nSUCCESS: Both results are identical!")

    else:

        print("Manual Result:", manual_result)
        print("Bound Flow Result:", bound_result)

        print("\nRESULTS DO NOT MATCH!")

else:
    print("Expense splitter tool was not executed.")

final_response = llm.invoke(messages)

print("\n========== FINAL NATURAL LANGUAGE ANSWER ==========")

print(final_response.content)
