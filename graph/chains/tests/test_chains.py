from dotenv import load_dotenv
from pprint import pprint

load_dotenv()
from graph.chains.retrieval_grader import GradeDocuments, retrieval_grader

from ingestions import retriever
from graph.chains.generation import generation_chain
from graph.chains.hallucination_grader import hallucination_grader
from graph.chains.router import question_router


def test_retrival_grader_answer_yes() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)
    doc_txt = docs[1].page_content
    res: GradeDocuments = retrieval_grader.invoke(
        {"document": doc_txt, "question": question}
    )
    assert res.binary_score == "yes"


def test_retrival_grader_answer_no() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)
    doc_txt = docs[1].page_content
    res: GradeDocuments = retrieval_grader.invoke(
        {"document": doc_txt, "question": "What is the capital of France"}
    )
    assert res.binary_score == "no"


def test_generation_chain() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)
    res = generation_chain.invoke({"context": docs, "question": question})
    print(res)


def test_hallucination_grader() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)
    generation = generation_chain.invoke({"context": docs, "question": question})
    res = hallucination_grader.invoke({"documents": docs, "generation": generation})
    assert res.binary_score


def test_hallucination_grader_no() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)
    generation = generation_chain.invoke({"context": docs, "question": question})
    res = hallucination_grader.invoke(
        {"documents": docs, "generation": "You can make a pizza with a dough"}
    )
    assert not res.binary_score


def test_question_router_vectorstore() -> None:
    question = "agent memory"
    res = question_router.invoke({"question": question})
    assert res.datasource == "vectorstore"


def test_question_router_websearch() -> None:
    question = "How to make a pizza"
    res = question_router.invoke({"question": question})
    assert res.datasource == "websearch"
