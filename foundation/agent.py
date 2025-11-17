from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI

from langgraph.graph import START, StateGraph, MessagesState
from langgraph.prebuilt import tools_condition, ToolNode

from dotenv import load_dotenv

# Load API credentials / config so the LangChain components can authenticate
load_dotenv()

def add(a: int, b: int) -> int:
    """Adds a and b.

    Args:
        a: first int
        b: second int
    """
    return a + b

def multiply(a: int, b: int) -> int:
    """Multiplies a and b.

    Args:
        a: first int
        b: second int
    """
    return a * b

def divide(a: int, b: int) -> float:
    """Divide a and b.

    Args:
        a: first int
        b: second int
    """
    return a / b

# Register the available math tools that the agent can call
tools = [add, multiply, divide]

# Define LLM with bound tools
llm = ChatOpenAI(model="gpt-4o")
# Give the LLM access to the tool schemas so it can issue tool-call outputs
llm_with_tools = llm.bind_tools(tools)

# System message
sys_msg = SystemMessage(content="You are a helpful assistant tasked with writing performing arithmetic on a set of inputs.")

# Node
def assistant(state: MessagesState):
   """Run one assistant step, prepending the system message before invoking."""
   return {"messages": [llm_with_tools.invoke([sys_msg] + state["messages"])]}

# Build graph
builder = StateGraph(MessagesState)
# Core assistant LLM node
builder.add_node("assistant", assistant)
# Executes whichever tool call the assistant returned
builder.add_node("tools", ToolNode(tools))
# Start -> assistant for first reasoning step
builder.add_edge(START, "assistant")
builder.add_conditional_edges(
    "assistant",
    # If the latest message (result) from assistant is a tool call -> tools_condition routes to tools
    # If the latest message (result) from assistant is a not a tool call -> tools_condition routes to END
    tools_condition,
)
builder.add_edge("tools", "assistant")

# Compile graph
react_graph = builder.compile()

# Example multi-step arithmetic instruction
messages = [HumanMessage(content="Add 3 and 4. Multiply the output by 2. Divide the output by 5")]
# Run the graph until completion and print the resulting message state
messages = react_graph.invoke({"messages": messages})
print(messages)
