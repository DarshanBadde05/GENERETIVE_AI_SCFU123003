
import os
import json
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found. Add it to your .env file.")
@tool
def check_calendar_availability(person: str, date: str) -> dict:
    """
    Check whether a person is available for a meeting on a given date.
    Date format: YYYY-MM-DD.
    """

    # Sample calendar data
    busy_schedule = {
        ("Rahul", "2026-12-10"): False,
        ("Priya", "2026-12-10"): True,
    }

    is_busy = busy_schedule.get((person, date), False)

    if is_busy:
        return {
            "person": person,
            "date": date,
            "available": False,
            "message": f"{person} is busy on {date}."
        }

    return {
        "person": person,
        "date": date,
        "available": True,
        "message": f"{person} is available on {date}."
    }

@tool
def get_timezone_offset(city: str) -> dict:
    """
    Get the UTC timezone offset for a city.
    """

    timezone_data = {
        "pune": {
            "timezone": "Asia/Kolkata",
            "offset": "UTC+05:30"
        },
        "mumbai": {
            "timezone": "Asia/Kolkata",
            "offset": "UTC+05:30"
        },
        "delhi": {
            "timezone": "Asia/Kolkata",
            "offset": "UTC+05:30"
        },
        "london": {
            "timezone": "Europe/London",
            "offset": "UTC+00:00"
        },
        "new york": {
            "timezone": "America/New_York",
            "offset": "UTC-05:00"
        }
    }

    result = timezone_data.get(city.lower())

    if result is None:
        return {
            "city": city,
            "error": "Timezone information not available."
        }

    return {
        "city": city,
        "timezone": result["timezone"],
        "utc_offset": result["offset"]
    }

@tool
def book_meeting(person: str, date: str, time: str) -> dict:
    """
    Book a meeting with a person on a given date and time.
    """

    return {
        "status": "success",
        "person": person,
        "date": date,
        "time": time,
        "confirmation": (
            f"Meeting successfully booked with {person} "
            f"on {date} at {time}."
        )
    }


llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    api_key=api_key
)

tools = [
    check_calendar_availability,
    get_timezone_offset,
    book_meeting
]

tool_map = {tool.name: tool for tool in tools}

llm_with_tools = llm.bind_tools(
    tools,
    tool_choice="required"
)

def execute_tool_calls(ai_message):
    results = []

    for tool_call in ai_message.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        tool_id = tool_call["id"]

        print(f"\nTool selected: {tool_name}")
        print("Arguments:", tool_args)

        if tool_name not in tool_map:
            raise ValueError(f"Unknown tool: {tool_name}")

        result = tool_map[tool_name].invoke(tool_args)

        print("Tool result:", result)

        results.append(
            ToolMessage(
                content=json.dumps(result),
                tool_call_id=tool_id
            )
        )

    return results


print("\n" + "=" * 65)
print("QUERY 1: AVAILABILITY ONLY")
print("=" * 65)

availability_query = (
    "Is Rahul available for a meeting on 2026-12-10? "
    "Only check his calendar availability. "
    "Do not check timezone or book a meeting."
)

messages_1 = [
    SystemMessage(
        content=(
            "You are a meeting scheduling assistant. "
            "For this request, call only "
            "check_calendar_availability. "
            "Do not call any other tool."
        )
    ),
    HumanMessage(content=availability_query)
]

ai_message_1 = llm_with_tools.invoke(messages_1)

print("\nSuggested tool_calls for Query 1:")
print(json.dumps(ai_message_1.tool_calls, indent=2))

# Validate that only the availability tool was selected
query_1_names = [call["name"] for call in ai_message_1.tool_calls]

if query_1_names != ["check_calendar_availability"]:
    raise RuntimeError(
        f"Unexpected tools selected for Query 1: {query_1_names}"
    )

messages_1.append(ai_message_1)

tool_results_1 = execute_tool_calls(ai_message_1)
messages_1.extend(tool_results_1)

final_answer_1 = llm.invoke(messages_1)

print("\nFinal Answer for Query 1:")
print(final_answer_1.content)


print("\n" + "=" * 65)
print("QUERY 2: FULL MEETING BOOKING")
print("=" * 65)

booking_query = (
    "Schedule a meeting with Rahul on 2026-12-10 at 10:00 AM "
    "in Pune. First check whether Rahul is available. "
    "Then get Pune's timezone offset. If Rahul is available, "
    "book the meeting using the local time and timezone information."
)

booking_messages = [
    SystemMessage(
        content=(
            "You are a meeting scheduling assistant. "
            "Complete this booking in three separate stages. "
            "Stage 1: call only check_calendar_availability "
            "using the person and date from the request. "
            "Stage 2: after receiving the availability result, "
            "call only get_timezone_offset for the requested city. "
            "Stage 3: after receiving the timezone result, "
            "call only book_meeting, but only if the person is available. "
            "Use the exact person, date and requested local time. "
            "Include the timezone offset in the time argument. "
            "Never book if the person is unavailable."
        )
    ),
    HumanMessage(content=booking_query)
]

booking_tool_calls = []

print("\n--- BOOKING STAGE 1: CHECK AVAILABILITY ---")

stage_1_message = llm_with_tools.invoke(booking_messages)

print("\nSuggested tool_calls:")
print(json.dumps(stage_1_message.tool_calls, indent=2))

stage_1_names = [call["name"] for call in stage_1_message.tool_calls]

if stage_1_names != ["check_calendar_availability"]:
    raise RuntimeError(
        f"Unexpected tools in booking stage 1: {stage_1_names}"
    )

booking_tool_calls.extend(stage_1_message.tool_calls)
booking_messages.append(stage_1_message)

stage_1_results = execute_tool_calls(stage_1_message)
booking_messages.extend(stage_1_results)

availability_result = json.loads(stage_1_results[0].content)

if not availability_result.get("available", False):
    final_booking_answer = llm.invoke(booking_messages)

    print("\nFinal Booking Answer:")
    print(final_booking_answer.content)

else:


    print("\n--- BOOKING STAGE 2: GET TIMEZONE ---")

    booking_messages.append(
        HumanMessage(
            content=(
                "The person is available. Now call only "
                "get_timezone_offset for Pune. "
                "Do not book the meeting yet."
            )
        )
    )

    stage_2_message = llm_with_tools.invoke(booking_messages)

    print("\nSuggested tool_calls:")
    print(json.dumps(stage_2_message.tool_calls, indent=2))

    stage_2_names = [call["name"] for call in stage_2_message.tool_calls]

    if stage_2_names != ["get_timezone_offset"]:
        raise RuntimeError(
            f"Unexpected tools in booking stage 2: {stage_2_names}"
        )

    booking_tool_calls.extend(stage_2_message.tool_calls)
    booking_messages.append(stage_2_message)

    stage_2_results = execute_tool_calls(stage_2_message)
    booking_messages.extend(stage_2_results)

    timezone_result = json.loads(stage_2_results[0].content)

    if "error" in timezone_result:
        raise RuntimeError(timezone_result["error"])

    print("\n--- BOOKING STAGE 3: BOOK MEETING ---")

    booking_messages.append(
        HumanMessage(
            content=(
                "The timezone lookup is complete. "
                f"The timezone is {timezone_result['timezone']} "
                f"with offset {timezone_result['utc_offset']}. "
                "Now call only book_meeting. Use Rahul, "
                "2026-12-10, and 10:00 AM with the timezone "
                "included in the time argument. "
                "Do not call the other tools again."
            )
        )
    )

    stage_3_message = llm_with_tools.invoke(booking_messages)

    print("\nSuggested tool_calls:")
    print(json.dumps(stage_3_message.tool_calls, indent=2))

    stage_3_names = [call["name"] for call in stage_3_message.tool_calls]

    if stage_3_names != ["book_meeting"]:
        raise RuntimeError(
            f"Unexpected tools in booking stage 3: {stage_3_names}"
        )

    booking_tool_calls.extend(stage_3_message.tool_calls)
    booking_messages.append(stage_3_message)

    stage_3_results = execute_tool_calls(stage_3_message)
    booking_messages.extend(stage_3_results)

    final_booking_answer = llm.invoke(booking_messages)

    print("\nFinal Booking Answer:")
    print(final_booking_answer.content)

print("\n" + "=" * 65)
print("FINAL TOOL CALL COMPARISON")
print("=" * 65)

print("\nQUERY 1 - Availability Only:")
print(json.dumps(ai_message_1.tool_calls, indent=2))

print("\nQUERY 2 - Full Booking:")
print(json.dumps(booking_tool_calls, indent=2))

print("\nTOOL CALL SUMMARY")
print("Query 1 tools:", query_1_names)
print(
    "Query 2 tools:",
    [call["name"] for call in booking_tool_calls]
)

print("\nExercise 9 completed successfully!")
