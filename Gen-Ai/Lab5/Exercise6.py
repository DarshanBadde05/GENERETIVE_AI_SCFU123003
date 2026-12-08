
import os
from dotenv import load_dotenv

from pydantic import BaseModel, Field
from typing import List

from langchain_groq import ChatGroq

from langchain_core.prompts import (
    PromptTemplate,
    ChatPromptTemplate
)

from langchain_core.output_parsers import (
    PydanticOutputParser
)


load_dotenv()

if not os.getenv("Groq_API_KEY"):
    raise ValueError(
        "OPENAI_API_KEY not found. Please configure your .env file."
    )


llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

class FitnessDetails(BaseModel):

    goal_type: str = Field(
        description=(
            "The main fitness goal, such as weight loss, "
            "muscle building, strength, endurance or general fitness."
        )
    )

    fitness_level: str = Field(
        description=(
            "Current fitness level: beginner, intermediate or advanced. "
            "Use beginner if the level is not specified."
        )
    )

    days_available: int = Field(
        description=(
            "Number of days available for workouts per week, "
            "between 1 and 7."
        )
    )

    equipment_access: str = Field(
        description=(
            "Available workout equipment, such as gym equipment, "
            "dumbbells, resistance bands or no equipment."
        )
    )

parser_step1 = PydanticOutputParser(
    pydantic_object=FitnessDetails
)


prompt_step1 = PromptTemplate(
    template="""
You are an expert fitness information extraction assistant.

Extract the following details from the user's fitness goal:

1. Goal Type
2. Current Fitness Level
3. Days Available Per Week
4. Equipment Access

Rules:

- Identify the primary fitness goal.
- Fitness level should be beginner, intermediate or advanced.
- Use the separately supplied days_per_week as the
  authoritative weekly availability.
- Do not use a conflicting number of days from the description.
- Equipment access should accurately reflect what the user has.
- If equipment is not mentioned, write "No equipment specified".
- If the fitness goal is unclear, write "General fitness".
- Do not invent personal information.

Fitness Goal Description:
{fitness_goal_text}

Days Per Week (user-provided):
{days_per_week}

{format_instructions}
""",
    input_variables=[
        "fitness_goal_text",
        "days_per_week"
    ],
    partial_variables={
        "format_instructions":
            parser_step1.get_format_instructions()
    }
)


chain_step1 = (
    prompt_step1
    | llm
    | parser_step1
)


class DayPlanEntry(BaseModel):

    day: str = Field(
        description="Day of the week, such as Monday or Tuesday."
    )

    workout_focus: str = Field(
        description="Main focus of the workout for this day."
    )

    exercises: List[str] = Field(
        description="List of exercises for this workout day."
    )

    sets_and_reps: str = Field(
        description="Recommended sets and repetitions for exercises."
    )

    duration: str = Field(
        description="Estimated workout duration."
    )

    recovery: str = Field(
        description="Rest, recovery or cool-down instructions."
    )

class WeeklyWorkoutPlan(BaseModel):

    weekly_plan: List[DayPlanEntry] = Field(
        description=(
            "A structured list of day-by-day workout plan entries. "
            "Include exactly the available number of workout days."
        )
    )


# Initialize Step 2 parser

parser_step2 = PydanticOutputParser(
    pydantic_object=WeeklyWorkoutPlan
)

prompt_step2 = ChatPromptTemplate.from_messages([

    (
        "system",
        """
You are a certified personal trainer.

Your responsibility is to create a safe, practical
and personalized weekly workout plan.

Use ONLY the structured fitness details supplied
to you from Step 1.

Do not request or use the original fitness goal description.

PLANNING RULES:

1. Match exercises to the user's fitness goal.
2. Scale exercise difficulty to the fitness level.
3. Use only the equipment the user has access to.
4. If no equipment is available, suggest bodyweight exercises.
5. Schedule exactly the available number of workout days.
6. Include appropriate recovery between demanding sessions.
7. Avoid training the same muscle groups intensely
   on consecutive days.
8. Include warm-up and cool-down guidance.
9. Keep workouts manageable for beginners.
10. Do not recommend extreme exercise volumes.
11. Do not assume the user has injuries or medical conditions.
12. If an exercise causes pain, advise stopping it.

IMPORTANT:

Return a structured weekly plan.
The number of entries must equal days_available.
Each entry must represent one workout day.
"""
    ),

    (
        "human",
        """
Create a weekly workout plan using these
structured fitness details.

FITNESS DETAILS:

Goal Type:
{goal_type}

Fitness Level:
{fitness_level}

Days Available Per Week:
{days_available}

Equipment Access:
{equipment_access}

Generate a day-by-day workout plan.

For each workout day include:
- Day
- Workout Focus
- Exercises
- Sets and Repetitions
- Duration
- Recovery Instructions

{format_instructions}
"""
    )

])


# Create Step 2 chain

chain_step2 = (
    prompt_step2
    | llm
    | parser_step2
)

def run_pipeline(fitness_goal_text, days_per_week):

    print("\n" + "=" * 65)
    print("WORKOUT GOAL TO WEEKLY PLAN PIPELINE")
    print("=" * 65)

    print("\nSTEP 1: FITNESS GOAL EXTRACTION")
    print("-" * 65)

    fitness_result = chain_step1.invoke({

        "fitness_goal_text": fitness_goal_text,

        "days_per_week": days_per_week

    })

    print("\nExtracted Fitness Details:")

    print(
        fitness_result.model_dump_json(indent=4)
    )

    print("\nSTEP 2: WEEKLY WORKOUT PLAN GENERATION")
    print("-" * 65)

    workout_result = chain_step2.invoke({

        **fitness_result.model_dump(),

        "format_instructions":
            parser_step2.get_format_instructions()

    })

    print("\nGenerated Weekly Workout Plan:")

    print(
        workout_result.model_dump_json(indent=4)
    )

    final_output = {

        "fitness_details":
            fitness_result.model_dump(),

        "weekly_workout_plan":
            workout_result.model_dump()

    }

    return final_output


# =====================================================
# 4. MAIN PROGRAM
# =====================================================

if __name__ == "__main__":

    print("\n")
    print("*" * 65)
    print(" WORKOUT GOAL TO WEEKLY PLAN GENERATOR ")
    print("*" * 65)

    print("\nDescribe your fitness goal:\n")

    fitness_goal_text = input(
        "Fitness Goal: "
    ).strip()

    print("\nHow many days per week can you exercise?")

    try:

        days_per_week = int(
            input("Days per week (1-7): ").strip()
        )

        if not 1 <= days_per_week <= 7:
            raise ValueError(
                "Days per week must be between 1 and 7."
            )

        if not fitness_goal_text:
            raise ValueError(
                "Fitness goal description cannot be empty."
            )

        # Run complete pipeline

        result = run_pipeline(
            fitness_goal_text,
            days_per_week
        )

        print("\n" + "=" * 65)
        print("PIPELINE COMPLETED SUCCESSFULLY")
        print("=" * 65)

    except ValueError as error:

        print("\nInput Error:")
        print(error)

    except Exception as error:

        print("\nAn error occurred:")
        print(error)
