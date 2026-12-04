from dotenv import load_dotenv
from pathlib import Path
from typing import Annotated, TypedDict

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from langchain_core.tools import Tool, tool
from langchain_core.messages import HumanMessage, BaseMessage

from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition


load_dotenv()


llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.7
)

# ============================================================
# PDF
# ============================================================

pdf_path = (
    Path(__file__).parent
    / "DATA"
    / "Introduction to Machine Learning .pdf"
)

loader = PyPDFLoader(str(pdf_path))

documents = loader.load()

print(len(documents))


# ============================================================
# TEXT SPLITTER
# ============================================================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(documents)

print(len(chunks))


# ============================================================
# EMBEDDINGS
# ============================================================

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# ============================================================
# FAISS
# ============================================================

vectorstore = FAISS.from_documents(
    chunks,
    embedding_model
)

print(vectorstore)


# ============================================================
# RETRIEVER
# ============================================================

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)


print(
    len(
        retriever.invoke(
            "what is k-means clustering?"
        )
    )
)


# ============================================================
# RAG TOOL
# ============================================================

@tool
def rag_tool(query: str):
    """
    Retrieve relevant information from the pdf documents.
    Use this tool when the user asks factual/conceptual questions
    that might be answered from the stored documents.
    """

    result = retriever.invoke(query)

    context = [
        doc.page_content
        for doc in result
    ]

    metadata = [
        doc.metadata
        for doc in result
    ]

    return {
        "context": context,
        "metadata": metadata,
        "query": query
    }


# ============================================================
# TOOLS
# ============================================================

tools = [rag_tool]

llm_with_tools = llm.bind_tools(tools)


# ============================================================
# CHAT STATE
# ============================================================

class ChatState(TypedDict):

    messages: Annotated[
        list[BaseMessage],
        add_messages
    ]


# ============================================================
# CHAT NODE
# ============================================================

def chat_node(state: ChatState):

    messages = state["messages"]

    last_message = messages[-1]

    if isinstance(last_message, HumanMessage):

        query = last_message.content

        result = rag_tool.invoke(query)

        context = result["context"]

        context_str = "\n".join(context)

        response = llm_with_tools.invoke(
            f"""
Answer the following question based on
the context provided.

Context:
{context_str}

Question:
{query}

Answer:
"""
        )

        return {
            "messages": [response]
        }

    else:

        return {
            "messages": []
        }


# ============================================================
# TOOL NODE
# ============================================================

tool_node = ToolNode(tools)


# ============================================================
# GRAPH
# ============================================================

graph = StateGraph(ChatState)


# ============================================================
# ADD NODES
# ============================================================

graph.add_node(
    "chat",
    chat_node
)

graph.add_node(
    "tools",
    tool_node
)


# ============================================================
# ADD EDGES
# ============================================================

graph.add_edge(
    START,
    "chat"
)

graph.add_conditional_edges(
    "chat",
    tools_condition
)

graph.add_edge(
    "tools",
    "chat"
)


# ============================================================
# COMPILE
# ============================================================

chatbot = graph.compile()


print(chatbot)


# ============================================================
# INVOKE
# ============================================================

result = chatbot.invoke(
    {
        "messages": [
            HumanMessage(
                content="what is k-means clustering?"
            )
        ]
    }
)


print("\nFinal Answer:")
print(
    result["messages"][-1].content
)