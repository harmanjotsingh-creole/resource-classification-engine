# graph.py

"""
Defines the LangGraph state and graph for the AWS resource classification pipeline.
"""
import json
from typing import TypedDict, List, Dict, Annotated
from langgraph.graph import StateGraph, END
from agents import get_contextualizer_agent, get_classifier_agent

# Define the state for the graph
class GraphState(TypedDict):
    """
    Represents the state of our graph.
    """
    # Inputs
    config_csv: str
    explorer_csv: str
    resource_chunks: List[List[Dict]]
    
    # Internal State
    staging_context: str
    classified_resources: List[Dict]
    current_chunk_index: int

# Define the graph nodes
def generate_context_node(state: GraphState):
    """
    Node to generate the staging context by invoking the Contextualizer agent.
    """
    print("---Node: Generating Context---")
    contextualizer = get_contextualizer_agent()
    response = contextualizer.invoke({
        "config_csv": state["config_csv"],
        "explorer_csv": state["explorer_csv"]
    })
    return {"staging_context": response.content}

def classify_chunk_node(state: GraphState):
    """
    Node to classify a single resource chunk using the Classifier agent.
    """
    print(f"---Node: Classifying Chunk {state['current_chunk_index'] + 1}/{len(state['resource_chunks'])}---")
    classifier = get_classifier_agent()
    
    current_chunk = state["resource_chunks"][state["current_chunk_index"]]
    
    # The agent expects a JSON string
    chunk_json_string = json.dumps(current_chunk)
    
    response = classifier.invoke({
        "staging_context": state["staging_context"],
        "resource_chunk": chunk_json_string
    })
    
    # The response is a dict with a 'resources' key
    newly_classified = response
    
    # Append the new results to the master list
    all_classified_so_far = state["classified_resources"] + newly_classified
    
    return {
        "classified_resources": all_classified_so_far,
        "current_chunk_index": state["current_chunk_index"] + 1
    }

# Define the conditional logic for the graph
def should_continue(state: GraphState):
    """
    Determines whether to continue to the classification node or end the process.
    """
    if state["current_chunk_index"] < len(state["resource_chunks"]):
        return "continue"
    else:
        return "end"

# Compile the graph
def create_graph():
    """
    Creates and compiles the LangGraph for the classification pipeline.
    """
    workflow = StateGraph(GraphState)

    # Add the nodes
    workflow.add_node("context_generator", generate_context_node)
    workflow.add_node("chunk_classifier", classify_chunk_node)

    # Set the entrypoint
    workflow.set_entry_point("context_generator")

    # Add the edges
    workflow.add_edge("context_generator", "chunk_classifier")
    workflow.add_conditional_edges(
        "chunk_classifier",
        should_continue,
        {
            "continue": "context_generator",
            "end": END,
        },
    )

    # Compile the graph into a runnable app
    app = workflow.compile()
    print("---Graph Compiled---")
    return app
