from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field
from typing import Type
import asyncio

class InputCGPA(BaseModel):
    marks: float = Field(description="Student marks")
class CGPATOOL(BaseTool):

    name: str = "cgpa_tool"
    description: str = "This tool converts marks to CGPA"
    args_schema: Type[BaseModel] = InputCGPA
    def _run(self, marks: float) -> float:
        return marks / 9.5
    async def _arun(self, marks: float) -> float:
        return marks / 9.5 

cgpatool = CGPATOOL()
result = cgpatool.invoke({"marks": 46})

print("CGPA:", result)
async def main():
    result = await cgpatool.ainvoke({"marks": 50})
    print("Async CGPA:", result)

asyncio.run(main())