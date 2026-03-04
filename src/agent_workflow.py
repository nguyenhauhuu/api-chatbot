import os
import requests
from typing import TypedDict, List, Optional

from langchain_core.documents import Document
from langgraph.graph import StateGraph, END

from flashrank import Ranker, RerankRequest

from src.hybrid_retriever import hybrid_retrieve_full
from src.config import KAGGLE_LLM_URL


# ==========================================================
# 1. INIT RERANKER
# ==========================================================

print("⏳ Loading FlashRank model...")

ranker = Ranker(
    model_name="ms-marco-MiniLM-L-12-v2",
    cache_dir="./flashrank_cache"
)

print("✅ FlashRank ready")


# ==========================================================
# 2. LLM CALL
# ==========================================================

def call_kaggle_llm(prompt: str, max_tokens: int = 1500) -> str:

    try:

        response = requests.post(
            KAGGLE_LLM_URL,
            json={
                "prompt": prompt,
                "max_tokens": max_tokens
            },
            headers={"Content-Type": "application/json"},
            timeout=300
        )

        if response.status_code == 200:
            return response.json().get("response", "").strip()

        print("❌ LLM API Error:", response.text)
        return "NONE"

    except Exception as e:

        print("❌ LLM connection error:", e)
        return "NONE"


# ==========================================================
# 3. STATE
# ==========================================================

class AgentState(TypedDict):

    question: str

    policy_query: Optional[str]
    market_query: Optional[str]
    theory_query: Optional[str]

    policy_docs: Optional[List[Document]]
    market_docs: Optional[List[Document]]
    theory_docs: Optional[List[Document]]

    final_context: List[Document]

    final_answer: str


# ==========================================================
# 4. QUERY ROUTER
# ==========================================================

def query_router_node(state: AgentState):

    print("\n--- 🧠 QUERY ROUTER ---")

    question = state["question"]

    prompt = f"""
        Nhiệm vụ: tạo truy vấn tìm kiếm từ câu hỏi người dùng.

        Có 3 nguồn dữ liệu:

        POLICY → luật, nghị định, thuế, quy định, chính sách  
        MARKET → thị trường, chi phí, doanh thu, xu hướng  
        THEORY → khái niệm kinh doanh, mô hình quản trị  

        Quy tắc:
        - Viết truy vấn tìm kiếm cho từng nguồn nếu liên quan.
        - Không liên quan → NONE.
        - Không giải thích.
        - Truy vấn ngắn gọn.

        Trả lời đúng định dạng:

        POLICY: <query hoặc NONE>
        MARKET: <query hoặc NONE>
        THEORY: <query hoặc NONE>

        Câu hỏi:
        {question}
        """

    response = call_kaggle_llm(prompt, 128)

    policy_q = "NONE"
    market_q = "NONE"
    theory_q = "NONE"

    for line in response.split("\n"):

        if ":" not in line:
            continue

        key, value = line.split(":", 1)

        key = key.strip().upper()
        value = value.strip()

        if value.upper() == "NONE":
            continue

        if key == "POLICY":
            policy_q = value

        elif key == "MARKET":
            market_q = value

        elif key == "THEORY":
            theory_q = value

    print("Policy:", policy_q)
    print("Market:", market_q)
    print("Theory:", theory_q)

    return {
        "policy_query": policy_q,
        "market_query": market_q,
        "theory_query": theory_q
    }


# ==========================================================
# 5. ROUTER LOGIC
# ==========================================================

def route_logic(state: AgentState):

    nodes = []

    if state.get("policy_query", "NONE").upper() != "NONE":
        nodes.append("policy_node")

    if state.get("market_query", "NONE").upper() != "NONE":
        nodes.append("market_node")

    if state.get("theory_query", "NONE").upper() != "NONE":
        nodes.append("theory_node")

    if not nodes:
        return ["generator"]

    return nodes


# ==========================================================
# 6. RETRIEVAL NODES
# ==========================================================

def policy_node(state: AgentState):

    print("\n--- 🔍 POLICY SEARCH ---")

    query = state["policy_query"]

    docs = hybrid_retrieve_full(
        query=query,
        category="policy",
        top_k=5
    )

    return {"policy_docs": docs}


def market_node(state: AgentState):

    print("\n--- 🔍 MARKET SEARCH ---")

    query = state["market_query"]

    docs = hybrid_retrieve_full(
        query=query,
        category="market",
        top_k=5
    )

    return {"market_docs": docs}


def theory_node(state: AgentState):

    print("\n--- 🔍 THEORY SEARCH ---")

    query = state["theory_query"]

    docs = hybrid_retrieve_full(
        query=query,
        category="theory",
        top_k=5
    )

    return {"theory_docs": docs}


# ==========================================================
# 7. MERGE + RERANK
# ==========================================================

def rerank_node(state: AgentState):

    print("\n--- ⚖️ MERGE + RERANK ---")

    question = state["question"]

    all_docs = []

    # -----------------------------
    # collect docs
    # -----------------------------

    for key, source_type in [
        ("policy_docs", "PHÁP LÝ"),
        ("market_docs", "THỊ TRƯỜNG"),
        ("theory_docs", "LÝ THUYẾT")
    ]:

        docs = state.get(key)

        if not docs:
            continue

        for d in docs:

            meta = d.metadata or {}
            meta["source_type"] = source_type
            d.metadata = meta

            all_docs.append(d)

    print("Total docs:", len(all_docs))

    if not all_docs:
        return {"final_context": []}

    # -----------------------------
    # prepare passages
    # -----------------------------

    passages = [
        {
            "id": str(i),
            "text": doc.page_content,
            "meta": doc.metadata
        }
        for i, doc in enumerate(all_docs)
    ]

    rerank_request = RerankRequest(
        query=question,
        passages=passages
    )

    results = ranker.rerank(rerank_request)[:5]

    ranked_docs = [
        Document(
            page_content=r["text"],
            metadata=r["meta"]
        )
        for r in results
    ]

    print("Top docs:", len(ranked_docs))

    return {"final_context": ranked_docs}

    print("\n--- ⚖️ MERGE + RERANK ---")

    question = state["question"]

    all_docs = []

    if state.get("policy_docs"):
        for d in state["policy_docs"]:
            meta = d.metadata or {}
            meta["source_type"] = "PHÁP LÝ"
            d.metadata = meta
            all_docs.append(d)

    if state.get("market_docs"):
        for d in state["market_docs"]:
            meta = d.metadata or {}
            meta["source_type"] = "THỊ TRƯỜNG"
            d.metadata = meta
            all_docs.append(d)

    if state.get("theory_docs"):
        for d in state["theory_docs"]:
            meta = d.metadata or {}
            meta["source_type"] = "LÝ THUYẾT"
            d.metadata = meta
            all_docs.append(d)

    print("Total docs:", len(all_docs))

    if not all_docs:
        return {"final_context": []}

    passages = [
        {
            "id": str(i),
            "text": doc.page_content,
            "meta": doc.metadata
        }
        for i, doc in enumerate(all_docs)
    ]

    rerank_request = RerankRequest(
        query=question,
        passages=passages
    )

    results = ranker.rerank(rerank_request)[:5]

    # filter score >= 0.5
    results = [r for r in results if r.get("score", 0) >= 0.5]
    ranked_docs = [
        Document(
            page_content=r["text"],
            metadata=r["meta"]
        )
        for r in results
    ]

    print("Top docs:", len(ranked_docs))

    return {"final_context": ranked_docs}


# ==========================================================
# 8. GENERATOR
# ==========================================================

def generator_node(state: AgentState):

    print("\n--- ✍️ GENERATING ANSWER ---")

    question = state["question"]
    docs = state.get("final_context", [])

    # -----------------------------
    # build context
    # -----------------------------

    if not docs:
        context_text = "Không tìm thấy dữ liệu phù hợp."
    else:

        context_parts = []

        for doc in docs:

            src = doc.metadata.get("source_type", "DOC")
            file = doc.metadata.get("source", "unknown")

            context_parts.append(
                f"[{src} - {file}]\n{doc.page_content}"
            )

        context_text = "\n\n".join(context_parts)

    # -----------------------------
    # prompt
    # -----------------------------

    prompt = f"""
        Bạn là trợ lý tư vấn khởi nghiệp tại Việt Nam.

        Chỉ sử dụng thông tin từ DỮ LIỆU THAM KHẢO.
        Không được tự suy đoán thêm nếu không có trong dữ liệu.

        DỮ LIỆU THAM KHẢO:
        {context_text}

        CÂU HỎI:
        {question}

        YÊU CẦU:

        1. Trả lời dựa trên dữ liệu đã cung cấp.
        2. Nếu thiếu thông tin hãy nói: "Chưa tìm thấy thông tin trong dữ liệu".
        3. Trả lời phải viết bằng Markdown 
    """

    answer = call_kaggle_llm(prompt, 512)

    # -----------------------------
    # collect sources
    # -----------------------------

    sources = list({
        doc.metadata.get("source", "unknown")
        for doc in docs
    })

    return {
        "final_answer": answer,
        "sources": sources
    }


# ==========================================================
# 9. BUILD GRAPH
# ==========================================================

workflow = StateGraph(AgentState)

workflow.add_node("query_router", query_router_node)

workflow.add_node("policy_node", policy_node)
workflow.add_node("market_node", market_node)
workflow.add_node("theory_node", theory_node)

workflow.add_node("reranker", rerank_node)

workflow.add_node("generator", generator_node)

workflow.set_entry_point("query_router")

workflow.add_conditional_edges(
    "query_router",
    route_logic,
    {
        "policy_node": "policy_node",
        "market_node": "market_node",
        "theory_node": "theory_node",
        "generator": "generator"
    }
)

workflow.add_edge("policy_node", "reranker")
workflow.add_edge("market_node", "reranker")
workflow.add_edge("theory_node", "reranker")

workflow.add_edge("reranker", "generator")

workflow.add_edge("generator", END)

app_workflow = workflow.compile()


# ==========================================================
# 10. TEST
# ==========================================================

# if __name__ == "__main__":

#     question = "có chính sách nào hiện tại hỗ trợ khởi nghiệp không?"

#     result = app.invoke({
#         "question": question
#     })

#     print("\n====================")
#     print("FINAL ANSWER\n")
#     print(result["final_answer"],"\n", result["final_context"])