
import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_groq import ChatGroq

from langchain_core.prompts import (
    PromptTemplate,
    ChatPromptTemplate
)

from langchain_core.output_parsers import (
    PydanticOutputParser,
    StrOutputParser
)


load_dotenv()

if not os.getenv("Groq_API_KEY"):
    raise ValueError(
        "Groq_API_KEY not found. Please configure your .env file."
    )

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

class SupportSummary(BaseModel):

    issue: str = Field(
        description=(
            "Clear description of the customer's problem. "
            "Preserve account ID, error code, order ID and other "
            "identifiers if they appear in the conversation. "
            "Use 'Not provided' when unavailable."
        )
    )

    customer_tone: str = Field(
        description=(
            "Customer's emotional tone, such as frustrated, "
            "angry, confused, neutral or satisfied."
        )
    )

    resolution_attempted: str = Field(
        description=(
            "Actions already attempted by the customer or support agent. "
            "Preserve relevant troubleshooting details. "
            "Use 'Not provided' if no action is mentioned."
        )
    )

parser_step1 = PydanticOutputParser(
    pydantic_object=SupportSummary
)

prompt_step1 = PromptTemplate(
    template="""
You are an expert customer support chat analyst.

Your task is to normalize a messy customer support
conversation into a clear structured summary.

Extract these three fields:

1. Issue:
   Explain the customer's main problem clearly.
   Preserve any account ID, error code, order ID,
   transaction ID or other important identifiers
   mentioned in the conversation.

2. Customer Tone:
   Identify the customer's emotional tone.
   Examples: frustrated, angry, confused,
   neutral, disappointed or satisfied.

3. Resolution Attempted:
   List the troubleshooting steps or solutions
   already attempted by the customer or support agent.

IMPORTANT RULES:
- Remove unnecessary conversational words.
- Do not invent missing information.
- Preserve important technical details.
- If information is unavailable, write "Not provided".
- Keep the summary accurate and concise.

Customer Support Chat Log:

{chat_log_text}

{format_instructions}
""",
    input_variables=["chat_log_text"],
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


class EscalationCheck(BaseModel):

    missing_fields: list[str] = Field(
        description=(
            "List of important missing information needed "
            "for escalation, such as account ID, error code, "
            "order ID, affected service or troubleshooting results."
        )
    )

    is_ready_to_escalate: bool = Field(
        description=(
            "True if sufficient information is available "
            "to escalate the issue; otherwise False."
        )
    )

parser_step2 = PydanticOutputParser(
    pydantic_object=EscalationCheck
)

prompt_step2 = ChatPromptTemplate.from_messages([

    (
        "system",
        """
You are an escalation-readiness reviewer
for a customer support department.

Your responsibility is to check whether a
customer support issue contains enough information
for technical or higher-level escalation.

Check the following information:

1. Clear description of the issue.
2. Customer account ID, if applicable.
3. Error code, if a technical error is reported.
4. Order or transaction ID, if applicable.
5. Resolution or troubleshooting attempts.
6. Relevant affected product or service.

IMPORTANT RULES:

- You will receive ONLY a structured support summary.
- Do not request or use the original chat log.
- Do not invent account IDs or error codes.
- Flag missing identifiers when they are relevant.
- Do not flag an error code if no technical error exists.
- Do not flag an order ID if no order-related issue exists.
- An angry or frustrated customer does not automatically
  make an issue ready for escalation.
- If the issue is unclear or essential information is missing,
  mark the case as not ready.
- If enough information is available, mark it as ready.
- Keep missing_fields specific and actionable.

Return the result using the required structured format.
"""
    ),

    (
        "human",
        """
Review the following structured customer support summary.

Issue:
{issue}

Customer Tone:
{customer_tone}

Resolution Attempted:
{resolution_attempted}

Identify missing information and determine
whether the issue is ready for escalation.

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


prompt_step3 = ChatPromptTemplate.from_messages([

    (
        "system",
        """
You are an experienced support operations lead.

Your responsibility is to prepare clear,
professional and prioritized escalation reports
for the support team.

Your report must help the support lead understand:

1. What happened?
2. How serious is the issue?
3. What has already been attempted?
4. What information is missing?
5. What action should happen next?

PRIORITY GUIDELINES:

HIGH:
- Service outage or major service failure.
- Security or account access concerns.
- Serious technical problems affecting customers.

MEDIUM:
- Repeated technical errors.
- Important functionality not working.
- Issues requiring additional technical investigation.

LOW:
- Minor questions or non-critical problems.

IMPORTANT RULES:

- Use only the structured summary and gap-check results.
- Do not use the original chat log.
- Never invent missing details.
- Clearly mention missing information.
- If the issue is not ready for escalation,
  recommend collecting the missing information first.
- If ready, provide the next escalation action.
- Explain the reason for the assigned priority.
- Use professional and simple language.
"""
    ),

    (
        "human",
        """
Prepare a prioritized customer support escalation report.

STRUCTURED SUPPORT SUMMARY:

Issue:
{issue}

Customer Tone:
{customer_tone}

Resolution Attempted:
{resolution_attempted}


ESCALATION READINESS CHECK:

Missing Fields:
{missing_fields}

Ready to Escalate:
{is_ready_to_escalate}


Prepare the report with these sections:

1. Escalation Title
2. Priority Level (High / Medium / Low)
3. Issue Summary
4. Customer Tone
5. Resolution Attempts
6. Missing Information
7. Escalation Readiness
8. Recommended Next Actions

Make the report clear and actionable.
"""
    )

])

parser_step3 = StrOutputParser()

chain_step3 = (
    prompt_step3
    | llm
    | parser_step3
)

def run_pipeline(chat_log_text):

    print("\n" + "=" * 65)
    print("CUSTOMER SUPPORT ESCALATION REPORT PIPELINE")
    print("=" * 65)


    print("\nSTEP 1: CHAT LOG NORMALIZATION")
    print("-" * 65)

    summary_result = chain_step1.invoke({
        "chat_log_text": chat_log_text
    })

    print("\nStructured Support Summary:")

    print(
        summary_result.model_dump_json(indent=4)
    )


    print("\nSTEP 2: ESCALATION READINESS CHECK")
    print("-" * 65)


    gap_result = chain_step2.invoke({

        **summary_result.model_dump(),

        "format_instructions":
            parser_step2.get_format_instructions()

    })

    print("\nFlagged Gaps and Readiness:")

    print(
        gap_result.model_dump_json(indent=4)
    )

    print("\nSTEP 3: ESCALATION REPORT GENERATION")
    print("-" * 65)


    report_result = chain_step3.invoke({

        **summary_result.model_dump(),

        "missing_fields": ", ".join(
            gap_result.missing_fields
        ) if gap_result.missing_fields else "None",

        "is_ready_to_escalate":
            gap_result.is_ready_to_escalate

    })

    print("\nFinal Escalation Report:")

    print(report_result)

    final_output = {

        "structured_summary":
            summary_result.model_dump(),

        "flagged_gaps":
            gap_result.model_dump(),

        "escalation_report":
            report_result

    }

    return final_output


if __name__ == "__main__":

    print("\n")
    print("*" * 65)
    print(" CUSTOMER SUPPORT CHAT TO ESCALATION REPORT ")
    print("*" * 65)

    print("\nPaste your customer support chat log.")
    print("Type END on a new line when finished.\n")

    chat_lines = []

    while True:

        line = input()

        if line.strip().upper() == "END":
            break

        chat_lines.append(line)

    chat_log_text = "\n".join(
        chat_lines
    ).strip()

    if not chat_log_text:

        print("\nError: Chat log cannot be empty.")

    else:

        try:

            result = run_pipeline(chat_log_text)

            print("\n" + "=" * 65)
            print("PIPELINE COMPLETED SUCCESSFULLY")
            print("=" * 65)

        except Exception as error:

            print("\nAn error occurred:")
            print(error)
