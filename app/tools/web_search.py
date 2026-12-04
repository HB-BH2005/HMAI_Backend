from langchain_core.tools import tool
from ddgs import DDGS


@tool
def web_search(query: str) -> str:
    """
    Search the internet for current information.

    Use this tool when the user asks about:
    - today's information
    - latest versions
    - recent news
    - current weather
    - current prices
    - events happening now

    CRITICAL ROUTING RULES:
    - Do NOT use this tool for conversational memory (e.g., "What is my name?", "Who am I?", "What did we just discuss?").
    - Do NOT use this tool to search for information inside uploaded documents or PDFs.
    - Do NOT use this tool for mathematical calculations, explanations of concepts, or general knowledge questions.

    Args:
        query:
            The search query.
    """

    try:
        results = []

        with DDGS() as ddgs:

            search_results = ddgs.text(
                query,
                max_results=3
            )

            for result in search_results:
                if "body" in result:
                    results.append(
                        result["body"]
                    )

        if not results:
            return "No results found."

        return "\n\n".join(results)

    except Exception as e:
        return f"Web search failed: {str(e)}"