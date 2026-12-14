import re
import time

from tools import web_search, scrape_url
from agents import write_chain, critic_chain

# Limits chosen for Groq's 8000 tokens/minute (1 token is about 4 characters)
MAX_SOURCES = 6          # webpages to read
RESEARCH_CHARS = 12000   # about 3000 tokens sent to the writer
CRITIC_CHARS = 10000     # about 2500 tokens sent to the critic
LIMIT_WAIT = 60          # seconds to let the token limit reset


def best_passages(text: str, topic: str, limit: int) -> str:
    """Keep the parts of a page that mention the topic and contain facts."""
    words = text.split()
    chunks = [" ".join(words[i:i + 80]) for i in range(0, len(words), 80)]
    keywords = {w for w in re.findall(r"\w+", topic.lower()) if len(w) > 2}

    def score(i):
        chunk = chunks[i].lower()
        matches = sum(chunk.count(k) for k in keywords)
        numbers = len(re.findall(r"\d+", chunk))
        return matches * 2 + min(numbers, 5)

    chosen, used = [], 0
    for i in sorted(range(len(chunks)), key=score, reverse=True):
        if used + len(chunks[i]) <= limit:
            chosen.append(i)
            used += len(chunks[i])

    return " ... ".join(chunks[i] for i in sorted(chosen))


def run_research_pipeline(topic: str, on_step=None) -> dict:

    state = {}

    def step(number, message):
        print(f"\nSTEP {number}: {message}")
        if on_step:
            on_step(number, message)

    start = time.perf_counter()

    # STEP 1: Search directly using Tavily
    step(1, "Searching the web ...")

    # Search the topic from different angles (uses no Groq tokens)
    queries = [
        topic,
        f"{topic} latest research and statistics",
        f"{topic} challenges and future outlook",
    ]

    results_per_query = []
    for query in queries:
        search_result = web_search.invoke({"query": query})
        results_per_query.append(
            re.findall(r"URL:\s*(https?://\S+)", str(search_result))
        )

    print("Search completed.")

    # Take URLs from each query in turn and remove duplicates
    urls = []
    for rank in range(max(map(len, results_per_query))):
        for found in results_per_query:
            if rank < len(found) and found[rank] not in urls:
                urls.append(found[rank])

    if not urls:
        raise ValueError("No URLs found in search results.")

    # STEP 2: Scrape webpages directly using Python
    step(2, "Reading webpages ...")

    scraped_content = []
    state["sources"] = []
    per_source = RESEARCH_CHARS // MAX_SOURCES

    for url in urls:
        if len(state["sources"]) == MAX_SOURCES:
            break

        try:
            content = str(scrape_url.invoke({"url": url}))

            # Skip error messages and blocked or empty pages
            if len(content) < 500:
                continue

            scraped_content.append(
                f"Source: {url}\n"
                f"Content: {best_passages(content, topic, per_source)}"
            )
            state["sources"].append(url)

        except Exception as e:
            print(f"Could not scrape {url}: {e}")

    if not scraped_content:
        raise ValueError("Could not scrape any webpage.")

    state["research"] = "\n\n".join(scraped_content)

    print("Reading completed.")

    # STEP 3: Generate report
    step(3, "Generating research report ...")

    state["report"] = write_chain.invoke({
        "topic": topic,
        "report": state["research"][:RESEARCH_CHARS + 1000]
    })

    print("Report generated.")

    # STEP 4: Critic evaluation
    step(4, "Evaluating report ...")

    print(f"Waiting {LIMIT_WAIT}s for the Groq token limit to reset ...")
    time.sleep(LIMIT_WAIT)

    report_text = getattr(state["report"], "content", state["report"])

    state["feedback"] = critic_chain.invoke({
        "report": report_text[:CRITIC_CHARS]
    })

    print("Evaluation completed.")

    state["time"] = round(time.perf_counter() - start, 2)
    print("\nTotal execution time:", state["time"], "seconds")

    return state


if __name__ == "__main__":

    topic = input("Enter a research topic : ")

    try:
        result = run_research_pipeline(topic)

        print("\n========== FINAL RESEARCH REPORT ==========\n")
        print(result["report"])

        print("\n========== CRITIC FEEDBACK ==========\n")
        print(result["feedback"])

    except Exception as e:
        print("\nPipeline Error:", e)
