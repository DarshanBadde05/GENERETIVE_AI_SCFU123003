# ## Exercise 2 — Research Paper Abstract to Layperson Summary Pipeline

# Build a 2-step pipeline. Step 1 extracts the research question, method, and key finding from a paper abstract as structured data. Step 2 generates a plain-language summary for a non-expert audience, using only the structured version from Step 1, not the original abstract.

# **Input:** `abstract_text`

# **Output:** the structured extraction from Step 1, and the layperson summary from Step 2

# **Step 1 — Template:** `PromptTemplate` &nbsp;|&nbsp; **Parser:** `PydanticOutputParser` (fields: `research_question`, `method`, `key_finding`)

# **Step 2 — Template:** `ChatPromptTemplate` (system persona: "science communicator explaining to a general audience") &nbsp;|&nbsp; **Parser:** `StrOutputParser`




import os
from dotenv import load_dotenv

from pydantic import BaseModel, Field

from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.output_parsers import (
    PydanticOutputParser,
    StrOutputParser
)

load_dotenv()

if not os.getenv("GROQ_API_KEY"):
    raise ValueError(
        "GROQ_API_KEY not found. Please configure your .env file."
    )

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

class ResearchExtraction(BaseModel):

    research_question: str = Field(
        description="The main research question addressed by the paper."
    )

    method: str = Field(
        description="The research methods, experiments, or techniques used."
    )

    key_finding: str = Field(
        description="The most important result or finding of the research."
    )


parser_step1 = PydanticOutputParser(
    pydantic_object=ResearchExtraction
)

prompt_step1 = PromptTemplate(
    template="""
You are an expert research paper analyst.

Read the following research paper abstract and extract:

1. Research question
2. Method
3. Key finding

Use only the information available in the abstract.
Do not invent information.

Abstract:
{abstract_text}

{format_instructions}
""",
    input_variables=["abstract_text"],
    partial_variables={
        "format_instructions": parser_step1.get_format_instructions()
    }
)

chain_step1 = prompt_step1 | llm | parser_step1

prompt_step2 = ChatPromptTemplate.from_messages([

    (
        "system",
        """
You are a science communicator explaining research
to a general audience.

Your task is to explain scientific information
in simple, clear and understandable language.

Instructions:
- Avoid complicated scientific terminology.
- Explain the research in everyday language.
- Make the explanation suitable for non-experts.
- Do not add information that is not provided.
- Preserve the original meaning of the findings.
- Write a short, meaningful paragraph.

IMPORTANT:
Use ONLY the structured research information
provided below. Do not request or use the original
research paper abstract.
"""
    ),

    (
        "human",
        """
Explain this structured research information
in simple language.

Research Question:
{research_question}

Method:
{method}

Key Finding:
{key_finding}

Write the layperson summary:
"""
    )

])

parser_step2 = StrOutputParser()

chain_step2 = prompt_step2 | llm | parser_step2

def run_pipeline(abstract_text):

    print("\n" + "=" * 60)
    print("STEP 1: STRUCTURED EXTRACTION")
    print("=" * 60)

    # Step 1 receives the original abstract
    structured_result = chain_step1.invoke({
        "abstract_text": abstract_text
    })

    # Display structured extraction
    print("\nResearch Question:")
    print(structured_result.research_question)

    print("\nMethod:")
    print(structured_result.method)

    print("\nKey Finding:")
    print(structured_result.key_finding)

    print("\n" + "=" * 60)
    print("STEP 2: LAYPERSON SUMMARY")
    print("=" * 60)

    # Step 2 receives ONLY the structured extraction.
    # The original abstract is NOT passed to this chain.

    summary_result = chain_step2.invoke(
        structured_result.model_dump()
    )

    print("\nLayperson Summary:")
    print(summary_result)

    return {
        "structured_extraction": structured_result.model_dump(),
        "layperson_summary": summary_result
    }

if __name__ == "__main__":

    print("\n")
    print("*" * 60)
    print(" RESEARCH PAPER ABSTRACT TO LAYPERSON SUMMARY")
    print("*" * 60)

    print("\nEnter your research paper abstract.")
    print("Type END on a new line when finished.\n")

    abstract_lines = []

    while True:
        line = input()

        if line.strip().upper() == "END":
            break

        abstract_lines.append(line)

    abstract_text = "\n".join(abstract_lines).strip()

    if not abstract_text:
        print("\nError: Abstract cannot be empty.")

    else:
        try:
            result = run_pipeline(abstract_text)

            print("\n" + "=" * 60)
            print("PIPELINE COMPLETED SUCCESSFULLY")
            print("=" * 60)

        except Exception as error:
            print("\nAn error occurred:")
            print(error)
