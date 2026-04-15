import os
from typing import List, Literal, Dict, Any
from typing_extensions import TypedDict
from pydantic import BaseModel, Field

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import END, StateGraph
from langchain_core.documents import Document

class GraphState(TypedDict):
    """
    Represents the state of our graph.

    Attributes:
        question: question
        generation: LLM generation
        documents: list of documents
        filtered_documents: list of relevant documents after grading
        messages: list of log messages to stream to the UI
    """
    question: str
    generation: str
    documents: List[Document]
    filtered_documents: List[Document]
    messages: List[Dict[str, Any]]


class GradeDocuments(BaseModel):
    """Binary score for relevance check on retrieved documents."""
    binary_score: str = Field(
        description="Documents are relevant to the question, 'yes' or 'no'"
    )

class GradeHallucinations(BaseModel):
    """Binary score for hallucination present in generation answer."""
    binary_score: str = Field(
        description="Answer is grounded in the facts, 'yes' or 'no'"
    )

class GradeAnswer(BaseModel):
    """Binary score to assess answer addresses question."""
    binary_score: str = Field(
        description="Answer addresses the question, 'yes' or 'no'"
    )

def build_self_rag_graph(api_key: str, vectorstore, k: int = 3):
    """
    Builds the Self-RAG LangGraph.
    """
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=api_key)

    # 1. Document Grader
    structured_llm_grader = llm.with_structured_output(GradeDocuments)
    system_grader = """You are a grader assessing relevance of a retrieved document to a user question. \n 
    If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant. \n
    It does not need to be a stringent test. The goal is to filter out erroneous retrievals. \n
    Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."""
    grade_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_grader),
            ("human", "Retrieved document: \n\n {document} \n\n User question: {question}"),
        ]
    )
    retrieval_grader = grade_prompt | structured_llm_grader

    # 2. Generator
    system_generate = """You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know, don't try to make up an answer. Use three sentences maximum and keep the answer concise."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_generate),
            ("human", "Question: {question}\n\nContext: {context}")
        ]
    )
    generator = prompt | llm | StrOutputParser()

    # 3. Hallucination Grader
    structured_llm_hallucination = llm.with_structured_output(GradeHallucinations)
    system_halluc = """You are a grader assessing whether an LLM generation is grounded in / supported by a set of retrieved facts. \n 
    Give a binary score 'yes' or 'no'. 'Yes' means that the answer is grounded in / supported by the set of facts."""
    hallucination_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_halluc),
            ("human", "Set of facts: \n\n {documents} \n\n LLM generation: {generation}"),
        ]
    )
    hallucination_grader = hallucination_prompt | structured_llm_hallucination

    # 4. Answer Grader
    structured_llm_answer = llm.with_structured_output(GradeAnswer)
    system_answer = """You are a grader assessing whether an answer addresses / resolves a question \n 
    Give a binary score 'yes' or 'no'. Yes' means that the answer resolves the question."""
    answer_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_answer),
            ("human", "User question: \n\n {question} \n\n LLM generation: {generation}"),
        ]
    )
    answer_grader = answer_prompt | structured_llm_answer

    # 5. Question Rewriter
    system_rewrite = """You a question re-writer that converts an input user question to a better version that is optimized \n 
    for vectorstore retrieval. Look at the input and try to reason about the underlying semantic intent / meaning."""
    rewrite_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_rewrite),
            ("human", "Here is the initial question: \n\n {question} \n Formulate an improved question."),
        ]
    )
    question_rewriter = rewrite_prompt | llm | StrOutputParser()

    # ==========================
    # Nodes
    # ==========================
    def retrieve(state: GraphState):
        """
        Retrieve documents from vectorstore
        """
        question = state["question"]
        messages = state.get("messages", [])
        
        documents = vectorstore.similarity_search(question, k=k)
        messages.append({
            "step": "Retrieve",
            "info": f"Retrieved {len(documents)} chunks for question: '{question}'"
        })
        return {"documents": documents, "messages": messages, "question": question}

    def filter_documents(state: GraphState):
        """
        Determines whether the retrieved documents are relevant to the question.
        """
        question = state["question"]
        documents = state["documents"]
        messages = state.get("messages", [])

        # Score each doc
        filtered_docs = []
        for d in documents:
            score = retrieval_grader.invoke({"question": question, "document": d.page_content})
            if score.binary_score.lower() == "yes":
                filtered_docs.append(d)
        
        messages.append({
            "step": "Grade Documents",
            "info": f"Filtered {len(documents) - len(filtered_docs)} irrelevant docs. Kept {len(filtered_docs)} docs."
        })

        return {"filtered_documents": filtered_docs, "messages": messages}

    def generate(state: GraphState):
        """
        Generate answer
        """
        question = state["question"]
        documents = state["filtered_documents"]
        messages = state.get("messages", [])

        # Format context
        context = "\n\n".join([d.page_content for d in documents])
        if not context:
             messages.append({"step": "Generate", "info": "No context available, returning standard message."})
             return {"generation": "I'm sorry, but I do not have enough relevant information in the uploaded documents to answer your question.", "messages": messages}
        
        # RAG generation
        generation = generator.invoke({"context": context, "question": question})
        messages.append({"step": "Generate", "info": "Answer generated."})
        
        return {"generation": generation, "messages": messages}

    def transform_query(state: GraphState):
        """
        Transform the query to produce a better question.
        Returns the new question so we can loop back to retrieval.
        """
        question = state["question"]
        messages = state.get("messages", [])

        better_question = question_rewriter.invoke({"question": question})
        messages.append({"step": "Transform Query", "info": f"Rewrote query to '{better_question}'"})

        return {"question": better_question, "messages": messages}

    # ==========================
    # Edges
    # ==========================
    def decide_to_generate(state: GraphState) -> Literal["transform_query", "generate"]:
        """
        Determines whether to generate an answer, or re-generate a question.
        """
        filtered_documents = state["filtered_documents"]

        if not filtered_documents:
            # All documents have been filtered check_relevance -> rewrite query
            return "transform_query"
        else:
            # We have relevant documents, so generate answer
            return "generate"

    def grade_generation_v_documents_and_question(state: GraphState) -> Literal["Useful", "Not Supported", "Not Useful"]:
        """
        Determines whether the generation is grounded in the document and answers question.
        """
        question = state["question"]
        documents = state["filtered_documents"]
        generation = state["generation"]

        # If no documents, we skipped generation basically
        if not documents:
            return "Useful"

        score = hallucination_grader.invoke({"documents": [d.page_content for d in documents], "generation": generation})
        hallucination = score.binary_score

        if hallucination.lower() == "yes":
            # Check question-answering
            score = answer_grader.invoke({"question": question, "generation": generation})
            answer_grade = score.binary_score
            if answer_grade.lower() == "yes":
                return "Useful"
            else:
                return "Not Useful"
        else:
            return "Not Supported"

    # ==========================
    # Build Graph
    # ==========================
    workflow = StateGraph(GraphState)

    # Define the nodes
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", filter_documents)
    workflow.add_node("generate", generate)
    workflow.add_node("transform_query", transform_query) 

    # Build graph
    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "grade_documents")

    workflow.add_conditional_edges(
        "grade_documents",
        decide_to_generate,
        {
            "transform_query": "transform_query",
            "generate": "generate",
        }
    )

    # Transform query goes back to retrieve
    workflow.add_edge("transform_query", "retrieve")

    # Check generation
    workflow.add_conditional_edges(
        "generate",
        grade_generation_v_documents_and_question,
        {
            "Not Supported": "generate", # Hallucination -> regenerate
            "Useful": END,               # Good answer -> finish
            "Not Useful": "transform_query", # Doesn't answer -> rewrite query
        }
    )

    app = workflow.compile()
    return app
