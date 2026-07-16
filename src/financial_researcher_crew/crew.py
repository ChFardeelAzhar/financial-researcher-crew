# src/financial_researcher/crew.py
from crewai import Agent, Crew, Process, Task, LLM
from crewai.project import CrewBase, agent, crew, task
from crewai_tools import SerperDevTool
import os
from dotenv import load_dotenv


load_dotenv(override=False)

CODEX_MODEL = os.getenv("CODEX_MODEL", "openai/gpt-5-mini")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openrouter/openai/gpt-4o-mini")


def build_llm() -> LLM:
    provider = os.getenv("LLM_PROVIDER", "openrouter").strip().lower()

    if provider == "openrouter":
        api_key = (
            os.getenv("OPENROUTER_API_KEY")
            or os.getenv("OPEN_ROUTER_API_KEY")
            or ""
        ).strip()
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY or OPEN_ROUTER_API_KEY is required.")

        return LLM(
            model=OPENROUTER_MODEL,
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
            temperature=0.2,
        )

    if provider == "codex":
        api_key = (os.getenv("CODEX_AUTH_TOKEN") or "").strip()
        if not api_key:
            raise RuntimeError("CODEX_AUTH_TOKEN is required when LLM_PROVIDER=codex.")
        if not api_key.startswith("sk-"):
            raise RuntimeError(
                "CODEX_AUTH_TOKEN is a Codex session/JWT token, not an OpenAI API key. "
                "Use LLM_PROVIDER=openrouter with OPEN_ROUTER_API_KEY, or set CODEX_AUTH_TOKEN "
                "to a real sk-... API key."
            )

        return LLM(
            model=CODEX_MODEL,
            api_key=api_key,
            temperature=0.2,
        )

    raise RuntimeError(
        f"Unsupported LLM_PROVIDER={provider!r}. Use 'openrouter' or 'codex'."
    )


@CrewBase
class ResearchCrew():
    """Research crew for comprehensive topic analysis and reporting"""

    def __init__(self):
        self.llm = build_llm()
    
    
    @agent
    def researcher(self) -> Agent:
        return Agent(
            config=self.agents_config['researcher'],  # type: ignore[index]
            llm=self.llm,
            verbose=True,
            tools=[SerperDevTool()]
        )

    @agent
    def analyst(self) -> Agent:
        return Agent(
            config=self.agents_config['analyst'],  # type: ignore[index]
            llm=self.llm,
            verbose=True
        )

    @task
    def research_task(self) -> Task:
        return Task(
            config=self.tasks_config['research_task']  # type: ignore[index]
        )

    @task
    def analysis_task(self) -> Task:
        return Task(
            config=self.tasks_config['analysis_task'],  # type: ignore[index]
            output_file='output/report.md'
        )

    @crew
    def crew(self) -> Crew:
        """Creates the research crew"""
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
        )
