
import os
import asyncio

from typing import Type
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from langchain.tools import BaseTool
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, ToolMessage

load_dotenv()

PRODUCTS = {
    "P1023": {
        "name": "Laptop",
        "stock": 15
    },
    "P1024": {
        "name": "Wireless Mouse",
        "stock": 0
    },
    "P1025": {
        "name": "Keyboard",
        "stock": 8
    },
    "P1026": {
        "name": "Headphones",
        "stock": 25
    }
}


class ProductStockInput(BaseModel):

    product_id: str = Field(
        description="Unique product ID, for example P1023"
    )


class ProductStockChecker(BaseTool):

    name: str = "product_stock_checker"

    description: str = (
        "Check whether a product is in stock using its product ID. "
        "Returns product name, available quantity and stock status."
    )

    args_schema: Type[BaseModel] = ProductStockInput

    # Common stock checking logic
    def check_stock(self, product_id: str) -> str:

        product = PRODUCTS.get(product_id)

        if product is None:
            return f"Product {product_id} was not found."

        quantity = product["stock"]
        name = product["name"]

        if quantity > 0:
            status = "In Stock"
        else:
            status = "Out of Stock"

        return (
            f"Product ID: {product_id}\n"
            f"Product Name: {name}\n"
            f"Available Quantity: {quantity}\n"
            f"Stock Status: {status}"
        )

    # Synchronous implementation
    def _run(self, product_id: str) -> str:

        print("Executing synchronous stock check...")

        return self.check_stock(product_id)

    # Asynchronous implementation
    async def _arun(self, product_id: str) -> str:

        print("Executing asynchronous stock check...")

        # Simulate asynchronous I/O
        await asyncio.sleep(0.5)

        return self.check_stock(product_id)


stock_tool = ProductStockChecker()


product_id = input("Enter product ID for sync check: ")

print("\n========== SYNCHRONOUS CALL ==========")

sync_result = stock_tool.invoke({
    "product_id": product_id
})

print(sync_result)


async def async_stock_check():

    product_id = input(
        "\nEnter product ID for async check: "
    )

    print("\n========== ASYNCHRONOUS CALL ==========")

    async_result = await stock_tool.ainvoke({
        "product_id": product_id
    })

    print(async_result)

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)

llm_with_tools = llm.bind_tools(
    [stock_tool],
    tool_choice="required"
)

user_query = input(
    "\nAsk about product availability: "
)

messages = [
    HumanMessage(content=user_query)
]


ai_message = llm_with_tools.invoke(messages)

print("\n========== MODEL SUGGESTED TOOL CALLS ==========")

print(ai_message.tool_calls)

messages.append(ai_message)


print("\n========== MANUAL TOOL EXECUTION ==========")

for tool_call in ai_message.tool_calls:

    if tool_call["name"] == "product_stock_checker":

        result = stock_tool.invoke(
            tool_call["args"]
        )

        print("Tool Name:", tool_call["name"])
        print("Arguments:", tool_call["args"])
        print("Tool Result:\n", result)

        messages.append(
            ToolMessage(
                content=str(result),
                tool_call_id=tool_call["id"]
            )
        )

final_response = llm.invoke(messages)

print("\n========== FINAL ANSWER ==========")

print(final_response.content)

if __name__ == "__main__":

    asyncio.run(async_stock_check())
