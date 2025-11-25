import os
from typing import Any

from phi.agent import Agent
from phi.llms.groq import Groq
from phi.tools.github import GithubTool

# Load required credentials from environment variables
GITHUB_TOKEN: str | None = os.getenv("GITHUB_TOKEN")
GROQ_API_KEY: str | None = os.getenv("GROQ_API_KEY")

if not GITHUB_TOKEN:
    raise EnvironmentError("GITHUB_TOKEN environment variable is required but not set.")
if not GROQ_API_KEY:
    raise EnvironmentError("GROQ_API_KEY environment variable is required but not set.")

# Configure the GitHub tool
github_tool = GithubTool(token=GITHUB_TOKEN)

# Configure the Groq LLM
llm = Groq(
    api_key=GROQ_API_KEY,
    model="llama3-8b-8192",
    temperature=0.0,
)

# Create the agent with the GitHub tool
agent = Agent(
    llm=llm,
    tools=[github_tool],
    system_prompt=(
        "You are a helpful assistant that can answer questions about "
        "GitHub repositories, issues, and code snippets using the GitHub tool. "
        "When a user asks about a repository, issue, or code, use the GitHub tool "
        "to fetch the relevant information and provide a concise, accurate answer."
    ),
)

def query_github(query: str) -> str:
    """
    Run a query against the GitHub agent and return the response.

    Parameters
    ----------
    query : str
        The natural language question to ask the agent.

    Returns
    -------
    str
        The agent's response, which may include information retrieved from GitHub.
    """
    return agent.run(query)

__all__ = ["query_github", "agent"]

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="GitHub query agent using Groq LLM.")
    parser.add_argument("query", type=str, help="The question to ask the agent.")
    args = parser.parse_args()

    response = query_github(args.query)
    print(response)