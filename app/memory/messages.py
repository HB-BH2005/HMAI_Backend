from typing import Any


async def get_conversation_messages(
    agent: Any,
    thread_id: str,
) -> dict:
    """
    Return the messages stored in a LangGraph thread
    in a UI-friendly structure.

    CHANGED:
    - Removed the old global synchronous `checkpointer` import.
    - Uses the already-created async LangGraph agent.
    - Lets LangGraph handle checkpoint deserialization correctly.
    """

    config = {
        "configurable": {
            "thread_id": thread_id,
        }
    }

    # Get the latest state from the active LangGraph agent.
    state = await agent.aget_state(config)

    if not state:
        return {
            "conversation_id": thread_id,
            "messages": [],
        }

    # LangGraph state values.
    channel_values = state.values or {}

    messages = channel_values.get(
        "messages",
        [],
    )

    result = []

    for message in messages:
        message_type = message.__class__.__name__

        if message_type == "HumanMessage":
            result.append(
                {
                    "role": "user",
                    "content": str(message.content),
                }
            )

        elif message_type == "AIMessage":
            # Do not expose tool-call-only AI messages to the UI.
            if message.content:
                result.append(
                    {
                        "role": "assistant",
                        "content": str(message.content),
                    }
                )

    return {
        "conversation_id": thread_id,
        "messages": result,
    }