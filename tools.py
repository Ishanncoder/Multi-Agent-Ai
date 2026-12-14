from langchain.tools import tool
from bs4 import BeautifulSoup
import requests
from tavily import TavilyClient
from dotenv import load_dotenv
import os
from rich import print
load_dotenv()

tavily = TavilyClient(os.getenv("TAVILY_API_KEY"))


@tool
def web_search(query: str) -> str:
    """Search the web for updated and reliable information.
    Return headings, URLs, and some information.
    """
    response = tavily.search(
        query=query,
        topic="news",
        time_range="week",
        max_results=3,
    )

    out = []

    for r in response["results"]:
        out.append(
            f"Title: {r.get('title', '')}\n"
            f"URL: {r.get('url', '')}\n"
            f"Snippet: {' '.join(r.get('content', '').split()[:100])}"
        )

    return "\n-----\n".join(out)



@tool
def scrape_url(url: str) -> str:
    """Scrape readable webpage content from the given URL.
    Return a maximum of 400 words.
    """

    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": "en-US,en;q=0.9"
        }

        # Send request
        resp = requests.get(
            url,
            headers=headers,
            timeout=10
        )

        resp.raise_for_status()

        # Parse HTML
        soup = BeautifulSoup(resp.text, "html.parser")

        # Remove unnecessary elements
        for tag in soup([
            "script", "style", "nav",
            "footer", "header", "noscript"
        ]):
            tag.decompose()

        # Extract readable text
        text = soup.get_text(separator=" ", strip=True)

        # Limit to 400 words
        words = text.split()[:200]

        return " ".join(words)

    except requests.exceptions.Timeout:
        return "Error: Request timed out after 10 seconds."

    except requests.exceptions.HTTPError as e:
        return f"HTTP Error: {str(e)}"

    except requests.exceptions.RequestException as e:
        return f"Request Error: {str(e)}"

    except Exception as e:
        return f"Unexpected Error: {str(e)}"

