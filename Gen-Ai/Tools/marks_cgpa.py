import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.tools import tool, StructuredTool
from pydantic import BaseModel, Field

load_dotenv()

# LLM
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.0,
    api_key=os.getenv("GROQ_API_KEY")
)

@tool
def cgpa(marks: float) -> float:
    """This function converts marks to CGPA"""
    return marks / 9.5

print(cgpa.invoke({"marks": 95}))

def cgpa_2(marks: float) -> float:
    """This function converts marks to CGPA"""
    return round(marks / 9.5, 2)

class InputMarks(BaseModel):
    marks: float = Field(
        description="Marks that need to be converted to CGPA"
    )

cgpa_tool = StructuredTool.from_function(
    func=cgpa_2,
    name="cgpa_2",
    description="This function converts marks to CGPA",
    args_schema=InputMarks
)

print("CGPA:", cgpa_tool.invoke({"marks": 90}))