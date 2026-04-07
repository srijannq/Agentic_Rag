from typing import Dict, Any

from graph.state import GraphState

from ingestions import retriever


def retrieve(state: GraphState) -> Dict[str, Any]:
    print("retrieving")
    question = state["question"]
    documents = retriever.invoke(question)
    return {"documents": documents, "question": question}
