from app.response import HMAIResponse


def build_response(result) -> HMAIResponse:

    messages = result.get("messages", [])

    answer = ""
    tools_used = []
    sources = []

    for message in messages:

        # Tool actually called
        if hasattr(message, "tool_calls") and message.tool_calls:
            for call in message.tool_calls:
                tool_name = call.get("name")

                if tool_name and tool_name not in tools_used:
                    tools_used.append(tool_name)

        # Tool result
        if message.__class__.__name__ == "ToolMessage":

            content = str(message.content)

            for line in content.splitlines():

                if line.startswith("Source:"):
                    source = line.replace("Source:", "").strip()

                    if source and source not in sources:
                        sources.append(source)

        # Final AI answer
        if message.__class__.__name__ == "AIMessage":
            if message.content:
                answer = str(message.content)

    return HMAIResponse(
        answer=answer,
        tools_used=tools_used,
        sources=sources,
    )