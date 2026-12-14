from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from tools import web_search ,scrape_url
from dotenv import load_dotenv
import os

load_dotenv()

groq = ChatGroq(api_key = os.getenv("GROQ_API_KEY") , model="openai/gpt-oss-120b",temperature=0)


# 1 agent

def build_search_agent():
    return create_agent(
        model=groq,
        tools= [web_search]
    )
    

# 2 agent

def build_read_agent():
    return create_agent(
        model=groq,
        tools=[scrape_url]
    )
    

# 3 writer chain


writer_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are a professional research report writer.

        Create a concise, well-organized research report using
        only the provided research information.

        Follow this exact structure:

        # Research Report: [Topic]

        ## 1. Introduction
        - Explain the topic in 2-3 sentences.
        - Briefly explain why it matters.

        ## 2. Key Findings
        - Present only the 4-5 most important findings.
        - Use numbered points.
        - Explain each finding in 2-3 sentences.
        - Avoid repeating information.

        ## 3. Conclusion
        - Summarize the main insights in 3-4 sentences.
        - Do not introduce new information.

        ## 4. Sources
        - List the URLs provided in the research.
        - Give each source a short title.
        - Never invent URLs.

        RULES:
        - Maximum 600 words.
        - Use simple, professional English.
        - Prefer short paragraphs and bullet points.
        - Avoid unnecessary background information.
        - Do not repeat the same finding.
        - Do not make unsupported claims.
        - Do not include lengthy explanations.
        """
    ),
    (
        "human",
        """
        Research topic: {topic}

        Research information:
        {report}

        Write the final research report.
        """
    )
])



write_chain = writer_prompt | groq | StrOutputParser()


# Critics chain


critic_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are a strict and objective research report evaluator.

        Evaluate the given research report based only on its content.

        Use this exact format:

        # Report Evaluation

        ## 1. Overall Assessment
        Write a maximum of 2 sentences.

        ## 2. Evaluation Scores
        Give scores out of 10:

        - Accuracy: X/10
        - Research Depth: X/10
        - Clarity: X/10
        - Structure: X/10
        - Source Quality: X/10

        ## 3. Strengths
        - List the 2 most important strengths.

        ## 4. Weaknesses
        - List the 2 most important weaknesses.
        - If there are no clear weaknesses, say so.

        ## 5. Improvements
        - Give the 3 most useful suggestions.

        ## 6. Final Score
        Give one overall score out of 10.
        Briefly justify your score in one sentence.

        RULES:
        - Maximum 250 words.
        - Be strict, fair, and objective.
        - Avoid unnecessary explanations.
        - Do not repeat the report.
        - Do not invent factual errors.
        - Do not give high scores without justification.
        """
    ),
    (
        "human",
        """
        Evaluate this research report:

        {report}
        """
    )
])



critic_chain = critic_prompt | groq | StrOutputParser()