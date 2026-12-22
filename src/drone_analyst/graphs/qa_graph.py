"""LangGraph tool-calling Analyst Q&A Agent grounded in Qdrant and SQLite."""

import json
import re
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langsmith import traceable

from drone_analyst.llm import AnalystLLMService, extract_text_content
from drone_analyst.schemas import QAResponse
from drone_analyst.storage.qdrant_store import QdrantFrameIndex
from drone_analyst.storage.sqlite_store import SQLiteOpsStore


class QAState(TypedDict):
    """State for the LangGraph Analyst Q&A workflow."""

    run_id: str | None
    question: str
    messages: Annotated[list[BaseMessage], add_messages]
    tools_used: list[str]
    cited_frames: list[dict[str, Any]]
    hops: int
    answer: str


class AnalystQAAgent:
    """Follow-up Q&A agent backed by LangGraph + LangChain @tools over Qdrant & SQLite."""

    def __init__(
        self,
        llm: AnalystLLMService,
        qdrant: QdrantFrameIndex,
        sqlite_store: SQLiteOpsStore,
    ):
        self.llm = llm
        self.qdrant = qdrant
        self.sqlite_store = sqlite_store

    def _make_tools(self, run_id: str | None):
        qdrant = self.qdrant
        sqlite_store = self.sqlite_store

        @tool
        def search_frames_semantic(
            query: str,
            zone: str = "",
            object_label: str = "",
        ) -> str:
            """Search indexed drone frames by natural language query, optional zone, and optional object label (e.g. truck, person)."""
            hits = qdrant.search_frames(
                query=query,
                run_id=run_id,
                zone=zone or None,
                object_label=object_label.lower() if object_label else None,
                limit=10,
            )
            return json.dumps(hits)

        @tool
        def query_frames_by_time(start_sec: float, end_sec: float) -> str:
            """Retrieve indexed drone frames within a timestamp window in seconds."""
            hits = qdrant.search_frames(
                query="",
                run_id=run_id,
                start_sec=start_sec,
                end_sec=end_sec,
                limit=20,
            )
            if not hits:
                hits = sqlite_store.query_frames_sql(
                    run_id=run_id,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    limit=20,
                )
            return json.dumps(hits)

        @tool
        def get_patrol_alerts(include_suppressed: bool = True) -> str:
            """Fetch security and safety alerts (confirmed and/or Critic-suppressed) for the patrol."""
            alerts = sqlite_store.list_alerts(run_id=run_id, include_suppressed=include_suppressed)
            return json.dumps(alerts)

        @tool
        def get_patrol_summary_and_entities() -> str:
            """Get the patrol summary, entity sighting counts, and run metrics."""
            if run_id:
                run = sqlite_store.get_run(run_id)
                if run:
                    return json.dumps(
                        {
                            "summary": run.summary,
                            "entity_counts": run.entity_counts,
                            "metrics": run.metrics.model_dump(),
                        }
                    )
            runs = sqlite_store.list_runs(limit=1)
            return json.dumps(runs[0] if runs else {"summary": "No patrol runs recorded yet.", "entity_counts": {}})

        return {
            "search_frames_semantic": search_frames_semantic,
            "query_frames_by_time": query_frames_by_time,
            "get_patrol_alerts": get_patrol_alerts,
            "get_patrol_summary_and_entities": get_patrol_summary_and_entities,
        }

    def _run_offline_graph(self, question: str, run_id: str | None, tools_map: dict[str, Any]) -> QAResponse:
        """Deterministic LangGraph workflow invoking real Qdrant/SQLite @tools when no live LLM key is active."""

        def plan_and_query(state: QAState) -> dict[str, Any]:
            q_lower = state["question"].lower()
            used: list[str] = []
            cited: list[dict[str, Any]] = []
            collected_blocks: list[str] = []

            # Time window query e.g. "between 45 and 60" or "00:01"
            range_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:to|and|-)\s*(\d+(?:\.\d+)?)\s*(?:s|sec|seconds)?", q_lower)
            if range_match:
                t1, t2 = float(range_match.group(1)), float(range_match.group(2))
                raw = tools_map["query_frames_by_time"].invoke({"start_sec": t1, "end_sec": t2})
                used.append("query_frames_by_time")
                frames = json.loads(raw)
                cited.extend(frames[:6])
                collected_blocks.append(("time_frames", frames))

            # Alerts query
            if any(k in q_lower for k in ("alert", "loiter", "midnight", "suppress", "critic", "danger", "threat", "recommend")):
                raw = tools_map["get_patrol_alerts"].invoke({"include_suppressed": True})
                used.append("get_patrol_alerts")
                alerts = json.loads(raw)
                collected_blocks.append(("alerts", alerts))

            # Summary / objects inventory query
            if any(k in q_lower for k in ("object", "what was", "summary", "how many", "repeat", "twice", "entities")):
                raw = tools_map["get_patrol_summary_and_entities"].invoke({})
                used.append("get_patrol_summary_and_entities")
                collected_blocks.append(("summary_info", json.loads(raw)))

            # Object / semantic search
            obj_filter = ""
            for cand in ("truck", "van", "car", "person", "animal"):
                if cand in q_lower:
                    obj_filter = cand
                    break

            if obj_filter or not collected_blocks or any(k in q_lower for k in ("show", "find", "where", "when", "gate", "garage", "f150")):
                raw = tools_map["search_frames_semantic"].invoke(
                    {"query": state["question"], "zone": "", "object_label": obj_filter}
                )
                used.append("search_frames_semantic")
                hits = json.loads(raw)
                for h in hits:
                    if not any(c.get("frame_index") == h.get("frame_index") and c.get("run_id") == h.get("run_id") for c in cited):
                        cited.append(h)
                collected_blocks.append(("frames", hits))

            # Synthesize grounded answer
            parts: list[str] = []
            for kind, payload in collected_blocks:
                if kind == "summary_info" and isinstance(payload, dict):
                    counts = payload.get("entity_counts") or {}
                    if counts:
                        counts_str = ", ".join(f"{k} ({v}x)" for k, v in counts.items())
                        parts.append(f"Observed entities: {counts_str}.")
                    if payload.get("summary"):
                        parts.append(f"Summary: {payload['summary']}")
                elif kind == "alerts":
                    if not payload:
                        parts.append("No alerts were raised.")
                    else:
                        confirmed = [a for a in payload if a.get("critic_status") != "SUPPRESSED"]
                        suppressed = [a for a in payload if a.get("critic_status") == "SUPPRESSED"]
                        if confirmed:
                            lines = "; ".join(f"[{a['severity']}] {a['message']}" for a in confirmed)
                            parts.append(f"Confirmed alerts ({len(confirmed)}): {lines}")
                        if suppressed:
                            lines = "; ".join(f"{a['message']} ({a['critic_rationale']})" for a in suppressed)
                            parts.append(f"Critic-suppressed alerts ({len(suppressed)}): {lines}")
                elif kind in ("time_frames", "frames"):
                    active = [f for f in payload if not f.get("gated_out")]
                    if active:
                        lines = "; ".join(
                            f"Frame {f.get('frame_index')} ({f.get('clock_time')}, {f.get('zone')}): {f.get('caption')}"
                            for f in active[:5]
                        )
                        parts.append(f"Matching frames ({len(active)}): {lines}")
                    elif payload:
                        parts.append(f"Found {len(payload)} gated static frame(s) in that window.")

            answer = " ".join(parts).strip() or "No matching records were found in the indexed patrol frames."
            return {"tools_used": used, "cited_frames": cited[:8], "answer": answer}

        builder = StateGraph(QAState)
        builder.add_node("plan_and_query", plan_and_query)
        builder.set_entry_point("plan_and_query")
        builder.add_edge("plan_and_query", END)
        graph = builder.compile()

        out = graph.invoke(
            {
                "run_id": run_id,
                "question": question,
                "messages": [],
                "tools_used": [],
                "cited_frames": [],
                "hops": 0,
                "answer": "",
            },
            config={"run_name": "analyst_qa_offline"},
        )
        return QAResponse(
            question=question,
            answer=out["answer"],
            cited_frames=out["cited_frames"],
            tools_used=out["tools_used"],
        )

    @traceable(name="analyst_qa_ask")
    def ask(self, question: str, run_id: str | None = None) -> QAResponse:
        """Answer a follow-up question over indexed patrol data using LangGraph + @tools."""
        tools_map = self._make_tools(run_id)
        chat_model = self.llm.chat_model

        if chat_model is None:
            return self._run_offline_graph(question, run_id, tools_map)

        model_with_tools = chat_model.bind_tools(list(tools_map.values()))

        def agent_node(state: QAState) -> dict[str, Any]:
            resp = model_with_tools.invoke(state["messages"])
            return {"messages": [resp], "hops": state["hops"] + 1}

        def tool_node(state: QAState) -> dict[str, Any]:
            last_msg = state["messages"][-1]
            tool_calls = getattr(last_msg, "tool_calls", []) or []
            new_msgs: list[ToolMessage] = []
            used = list(state["tools_used"])
            cited = list(state["cited_frames"])

            for tc in tool_calls:
                name = tc["name"]
                args = tc.get("args") or {}
                used.append(name)
                fn = tools_map.get(name)
                if fn is None:
                    result_str = json.dumps({"error": f"Unknown tool {name}"})
                else:
                    result_str = str(fn.invoke(args))
                    try:
                        parsed = json.loads(result_str)
                        if isinstance(parsed, list):
                            for item in parsed[:5]:
                                if isinstance(item, dict) and "frame_index" in item:
                                    cited.append(item)
                    except Exception:
                        pass
                new_msgs.append(ToolMessage(content=result_str, tool_call_id=tc["id"]))
            return {"messages": new_msgs, "tools_used": used, "cited_frames": cited[:8]}

        def route_agent(state: QAState) -> str:
            last = state["messages"][-1]
            if state["hops"] >= 4:
                return "done"
            if getattr(last, "tool_calls", None):
                return "tools"
            return "done"

        builder = StateGraph(QAState)
        builder.add_node("agent", agent_node)
        builder.add_node("tools", tool_node)
        builder.set_entry_point("agent")
        builder.add_conditional_edges("agent", route_agent, {"tools": "tools", "done": END})
        builder.add_edge("tools", "agent")
        graph = builder.compile()

        sys_msg = SystemMessage(
            content=(
                "You are a Drone Security Analyst Assistant. Always use your tools to inspect "
                "indexed frames, timestamps, alerts, and entity counts before answering. "
                "Cite specific clock times and zones in your answer."
            )
        )
        try:
            out = graph.invoke(
                {
                    "run_id": run_id,
                    "question": question,
                    "messages": [sys_msg, HumanMessage(content=question)],
                    "tools_used": [],
                    "cited_frames": [],
                    "hops": 0,
                    "answer": "",
                },
                config={"run_name": "analyst_qa_react", "recursion_limit": 20},
            )
            final_msg = out["messages"][-1]
            answer_text = extract_text_content(getattr(final_msg, "content", ""))
            if not answer_text:
                return self._run_offline_graph(question, run_id, tools_map)
            return QAResponse(
                question=question,
                answer=answer_text,
                cited_frames=out["cited_frames"],
                tools_used=out["tools_used"],
            )
        except Exception:
            return self._run_offline_graph(question, run_id, tools_map)
