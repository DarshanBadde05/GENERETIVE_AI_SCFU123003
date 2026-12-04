import os
from dotenv import load_dotenv
from typing import List
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from pydantic import BaseModel, Field

load_dotenv()

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.0,
    api_key=os.getenv("GROQ_API_KEY")
)


class QA(BaseModel):
    question: str
    answer: str


class Answers(BaseModel):
    answers: List[QA]


parser1 = PydanticOutputParser(
    pydantic_object=Answers
)
prompt1 = PromptTemplate(
    template="""
Extract interview questions and candidate answers.

Transcript:
{transcript}

{format_instructions}
""",
    input_variables=["transcript"],
    partial_variables={
        "format_instructions":
        parser1.get_format_instructions()
    }
)
def step1(transcript):

    chain = prompt1 | llm | parser1

    return chain.invoke({
        "transcript": transcript
    })

class Evaluation(BaseModel):
    skill: str
    demonstrated: bool
    evidence_or_gap: str


class Evaluations(BaseModel):
    evaluations: List[Evaluation]


parser2 = PydanticOutputParser(
    pydantic_object=Evaluations
)


prompt2 = ChatPromptTemplate.from_messages([

    (
        "system",
        "You are a technical interviewer. Evaluate skills using only candidate answers."
    ),

    (
        "user",
        """
Candidate Answers:
{answers}

Skills:
{skills}

{format_instructions}
"""
    )

])


def step2(answers, skills):

    chain = prompt2 | llm | parser2

    return chain.invoke({

        "answers":
        answers.model_dump_json(),

        "skills":
        skills,

        "format_instructions":
        parser2.get_format_instructions()

    })


class Score(BaseModel):
    skill: str
    rating: str
    comments: str


class Scorecard(BaseModel):
    scorecard: List[Score]
    overall_recommendation: str


parser3 = PydanticOutputParser(
    pydantic_object=Scorecard
)


prompt3 = ChatPromptTemplate.from_messages([

    (
        "system",
        "You are a hiring panel coordinator. Create a final candidate scorecard."
    ),

    (
        "user",
        """
Skill Evaluations:
{evaluations}

{format_instructions}
"""
    )

])


def step3(evaluations):

    chain = prompt3 | llm | parser3

    return chain.invoke({

        "evaluations":
        evaluations.model_dump_json(),

        "format_instructions":
        parser3.get_format_instructions()

    })
transcript = input("\nEnter Interview Transcript:\n")

skills = input(
    "\nEnter Skills to Assess:\n"
)

answers = step1(transcript)

evaluations = step2(
    answers,
    skills
)
scorecard = step3(
    evaluations
)
print("\n===== STEP 1: ANSWERS =====")

print(
    answers.model_dump_json(
        indent=4
    )
)
print("\n===== STEP 2: EVALUATION =====")

print(
    evaluations.model_dump_json(
        indent=4
    )
)
print("\n===== STEP 3: SCORECARD =====")

print(
    scorecard.model_dump_json(
        indent=4
    )
)