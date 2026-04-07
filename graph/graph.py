from langgraph.graph import StateGraph, END
from graph.consts import GENERATE, WEBSEARCH, GRADE_DOCUMENTS, RETRIEVE

from graph.nodes import generate, grade_documents, retrieve, web_search
from graph.state import GraphState
from graph.chains.answer_grader import answer_grader
from graph.chains.hallucination_grader import hallucination_grader
from graph.chains.router import question_router


def decide_to_generate(state: GraphState) -> str:
    print("---Assess Graded documents")

    if state["web_search"]:
        print(
            "---DECISION: NOT ALL DOCUMENTS ARE NOT RELEVANT TO QUESTION, INCLUDE WEB SEARCH---"
        )
        return WEBSEARCH
    else:
        print("---DECISION: GENERATE---")
        return GENERATE


def grade_generation_grounded_in_documents_and_question(state: GraphState) -> str:
    print("----Grade Hallucinations-----")
    question = state["question"]
    docs = state["documents"]
    generation = state["generation"]
    score = hallucination_grader.invoke({"documents": docs, "generation": generation})
    if score.binary_score:
        print("---DECISION: GENERATION IS GROUNDED IN DOCUMENTS---")
        print("---GRADE GENERATION vs QUESTION---")
        score = answer_grader.invoke({"question": question, "generation": generation})
        if score.binary_score:
            print("---DECISION: GENERATION ADDRESSES QUESTION---")
            return "useful"
        else:
            print("---DECISION: GENERATION DOES NOT ADDRESS QUESTION---")
            return "not useful"
    else:
        print("---DECISION: GENERATION IS NOT GROUNDED IN DOCUMENTS, RE-TRY---")
        return "not supported"


def route_questions(state: GraphState) -> str:
    print("---Deciding where to route---")
    question = state["question"]
    res = question_router.invoke({"question": question})
    if res.datasource == "vectorstore":
        return RETRIEVE
    else:
        return WEBSEARCH


workflow = StateGraph(state_schema=GraphState)
workflow.add_node(GENERATE, generate)
workflow.add_node(RETRIEVE, retrieve)
workflow.add_node(WEBSEARCH, web_search)
workflow.add_node(GRADE_DOCUMENTS, grade_documents)

workflow.set_conditional_entry_point(
    route_questions, {RETRIEVE: RETRIEVE, WEBSEARCH: WEBSEARCH}
)
workflow.add_edge(RETRIEVE, GRADE_DOCUMENTS)
workflow.add_conditional_edges(
    GRADE_DOCUMENTS, decide_to_generate, {WEBSEARCH: WEBSEARCH, GENERATE: GENERATE}
)
workflow.add_conditional_edges(
    GENERATE,
    grade_generation_grounded_in_documents_and_question,
    {"not supported": GENERATE, "not useful": WEBSEARCH, "useful": END},
)
workflow.add_edge(WEBSEARCH, GENERATE)
workflow.add_edge(GENERATE, END)
app = workflow.compile()
app.get_graph().draw_mermaid_png(output_file_path="graph.png")
