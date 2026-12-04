from langchain_core.tools import tool
from tavily import TavilyClient

from app.config import TAVILY_API_KEY


@tool
def deep_search(query: str) -> str:
    """
    Perform a deep web search for complex research questions.

    Use this tool when the user asks for:
    - detailed research
    - complex web research
    - comparisons between technologies
    - information requiring multiple sources
    - comprehensive analysis
    - recent information that requires deeper investigation

    CRITICAL ROUTING RULES:
    - Do NOT use this tool for conversational memory (e.g., "What is my name?", "What did I just say?").
    - Do NOT use this tool for questions about uploaded documents or PDFs.
    - Do NOT use this tool for simple questions, basic arithmetic, general reasoning, or general knowledge that the model already knows.

    Args:
        query:
            The research question.
    """

    if not TAVILY_API_KEY:
        return "Tavily API key is not configured."

    try:
        client = TavilyClient(
            api_key=TAVILY_API_KEY
        )

        response = client.search(
            query=query,
            search_depth="advanced",
            max_results=5,
            include_answer=True,
        )

        results = []

        # Tavily-generated answer
        answer = response.get("answer")

        if answer:
            results.append(
                f"Research summary:\n{answer}"
            )

        # Search results
        for i, result in enumerate(
            response.get("results", []),
            start=1
        ):
            title = result.get(
                "title",
                "Unknown title"
            )

            url = result.get(
                "url",
                ""
            )

            content = result.get(
                "content",
                ""
            )

            results.append(
                f"Source {i}: {title}\n"
                f"URL: {url}\n"
                f"Content: {content}"
            )

        if not results:
            return "No relevant results were found."

        return "\n\n".join(results)

    except Exception as e:
        return f"Tavily deep search failed: {e}"