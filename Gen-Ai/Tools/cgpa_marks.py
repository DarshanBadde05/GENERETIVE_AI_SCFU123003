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
def marks(cgpa: float) -> float:
    """This function  CGPA to marks"""
    return cgpa* 9.5

print(marks.invoke({"cgpa": 9.5}))

def marks_2(cgpa: float) -> float:
    """This function CGPA to marks"""
    return round(cgpa *9.5, 2)

class InputMarks(BaseModel):
    cgpa: float = Field(
        description="Marks that need to be converted to CGPA"
    )

cgpa_tool = StructuredTool.from_function(
    func=marks_2,
    name="marks_2",
    description="This function converts marks to CGPA",
    args_schema=InputMarks
)

llm_with_tools = llm.bind_tools([cgpa_tool])

response = llm_with_tools.invoke(
    "Convert 9 CGPA into marks"
)
print(response.content)