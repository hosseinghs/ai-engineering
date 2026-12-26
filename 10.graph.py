from typing import TypedDict
from langgraph.graph import END, StateGraph

def add (state):
    return state + 1

def multiply (state):
    return state * 2

def should_continue(state):
    return END if state > 10 else 'multiply'

workflow = StateGraph(int)

workflow.add_node(multiply)
workflow.add_node(add)

workflow.add_edge('multiply', 'add')

# execute should_continue after the add method
workflow.add_conditional_edges('add', should_continue)
workflow.set_entry_point('multiply')

app = workflow.compile()

print(app.invoke(1))