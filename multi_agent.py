"""
Minimal multi-agent system using the Anthropic SDK.

Architecture:
  Orchestrator → delegates subtasks via tool calls to specialized sub-agents
  - ResearchAgent: gathers facts about a topic
  - WriterAgent:   drafts a short summary from those facts
"""

import os
import json
import anthropic

client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
MODEL = "claude-opus-4-7"


# ---------- Sub-agents ----------

def research_agent(topic: str) -> str:
    """Return key facts about the topic."""
    response = client.messages.create(
        model=MODEL,
        max_tokens=512,
        thinking={"type": "adaptive"},
        messages=[{
            "role": "user",
            "content": f"List 3 key facts about: {topic}. Be concise.",
        }],
    )
    return next(b.text for b in response.content if b.type == "text")


def writer_agent(topic: str, facts: str) -> str:
    """Turn facts into a short readable summary."""
    response = client.messages.create(
        model=MODEL,
        max_tokens=512,
        thinking={"type": "adaptive"},
        messages=[{
            "role": "user",
            "content": (
                f"Write a 2-sentence summary about '{topic}' "
                f"using these facts:\n{facts}"
            ),
        }],
    )
    return next(b.text for b in response.content if b.type == "text")


# ---------- Tool definitions for the orchestrator ----------

TOOLS = [
    {
        "name": "research",
        "description": "Gather key facts about a topic.",
        "input_schema": {
            "type": "object",
            "properties": {"topic": {"type": "string", "description": "Topic to research"}},
            "required": ["topic"],
        },
    },
    {
        "name": "write_summary",
        "description": "Write a short summary from given facts.",
        "input_schema": {
            "type": "object",
            "properties": {
                "topic": {"type": "string"},
                "facts": {"type": "string", "description": "Facts to summarise"},
            },
            "required": ["topic", "facts"],
        },
    },
]


def run_tool(name: str, inputs: dict) -> str:
    if name == "research":
        return research_agent(inputs["topic"])
    if name == "write_summary":
        return writer_agent(inputs["topic"], inputs["facts"])
    raise ValueError(f"Unknown tool: {name}")


# ---------- Orchestrator ----------

def orchestrator(user_request: str) -> str:
    """Drive the multi-agent loop until the orchestrator is done."""
    messages = [{"role": "user", "content": user_request}]

    while True:
        response = client.messages.create(
            model=MODEL,
            max_tokens=1024,
            thinking={"type": "adaptive"},
            tools=TOOLS,
            messages=messages,
        )

        # Collect assistant turn (all blocks)
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            # Return the final text reply
            return next(b.text for b in response.content if b.type == "text")

        # Handle tool calls
        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                print(f"  → calling {block.name}({json.dumps(block.input)})")
                result = run_tool(block.name, block.input)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result,
                })

        messages.append({"role": "user", "content": tool_results})


# ---------- Entry point ----------

if __name__ == "__main__":
    task = "Explain quantum entanglement in simple terms"
    print(f"Task: {task}\n")
    answer = orchestrator(task)
    print(f"\nFinal answer:\n{answer}")
