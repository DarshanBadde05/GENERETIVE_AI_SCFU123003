
import os
import json

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage, SystemMessage

# Load environment variables
load_dotenv()

if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY is missing. Add it to your .env file.")
# Sample order database
orders = {
    "ORD-4521": {
        "status": "Shipped",
        "location": "Mumbai Distribution Center",
        "estimated_delivery": "December 12, 2026"
    },
    "ORD-7832": {
        "status": "Processing",
        "location": "Warehouse",
        "estimated_delivery": "December 15, 2026"
    },
    "ORD-9910": {
        "status": "Delivered",
        "location": "Customer address",
        "estimated_delivery": "December 7, 2026"
    }
}
# STEP 1: Create the order lookup tool
@tool
def get_order_status(order_id: str) -> str:
    """Look up the shipping status and delivery information using an order ID."""

    order = orders.get(order_id.upper())

    if order:
        return json.dumps({
            "order_id": order_id.upper(),
            "status": order["status"],
            "location": order["location"],
            "estimated_delivery": order["estimated_delivery"]
        })

    return json.dumps({
        "order_id": order_id.upper(),
        "status": "Not Found",
        "message": "No order was found with this order ID."
    })
# STEP 2: Initialize Groq model
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

# STEP 3: Bind the tool to the model
tools = [get_order_status]
llm_with_tools = llm.bind_tools(tools)

tool_map = {
    "get_order_status": get_order_status
}
# STEP 4: Run the complete pipeline
def run_pipeline(user_query):

    print("\n========== USER QUERY ==========")
    print(user_query)

    messages = [
        SystemMessage(
            content=(
                "You are an order tracking assistant. "
                "When the user asks about an order, use the "
                "get_order_status tool. Do not invent order information."
            )
        ),
        HumanMessage(content=user_query)
    ]

    # Ask model to decide whether to call the tool
    ai_message = llm_with_tools.invoke(messages)

    # Display suggested tool calls
    print("\n========== MODEL TOOL CALLS ==========")

    if not ai_message.tool_calls:
        print("No tool calls suggested.")
        print("\nModel response:", ai_message.content)
        return

    print(json.dumps(ai_message.tool_calls, indent=4))

    # STEP 5: Manually execute each tool call
    print("\n========== MANUAL TOOL EXECUTION ==========")

    tool_messages = []

    for tool_call in ai_message.tool_calls:

        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        tool_id = tool_call["id"]

        selected_tool = tool_map.get(tool_name)

        if selected_tool:
            result = selected_tool.invoke(tool_args)
        else:
            result = "Unknown tool requested."

        print(f"\nTool Name: {tool_name}")
        print(f"Tool Arguments: {tool_args}")
        print(f"Tool Result: {result}")

        tool_messages.append(
            ToolMessage(
                content=str(result),
                tool_call_id=tool_id
            )
        )

    # STEP 6: Send tool result back to model
    final_messages = messages + [ai_message] + tool_messages

    final_response = llm.invoke(final_messages)

    # STEP 7: Display final answer
    print("\n========== FINAL ANSWER ==========")
    print(final_response.content)

    return final_response.content

if __name__ == "__main__":

    user_query = input(
        "\nEnter your order query: "
    )

    run_pipeline(user_query)
