"""
Challenge 02: Structured Data Extraction
==========================================
Extract structured data from unstructured text using two approaches:

  Approach A — with_structured_output():
    Uses the model's native tool-calling to enforce the output schema.
    Most reliable method for models that support tool calling.

  Approach B — PydanticOutputParser:
    Injects format instructions into the prompt as text; parses LLM output.
    Fallback for models without native structured output support.

Pydantic models covered:
  - Simple flat schema (JobPosting)
  - Nested schema (ResearchPaper with nested Author and Citation)
  - Schema with lists and Optional fields (CompanyProfile)

Note: Uses a mock LLM for standalone execution. Replace MockStructuredLLM
with a real ChatOpenAI instance and call with_structured_output() for
production use.
"""

import json
from typing import Any, Optional
from pydantic import BaseModel, Field

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.callbacks.manager import CallbackManagerForLLMRun


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class JobPosting(BaseModel):
    """Structured representation of a job posting."""
    title: str = Field(description="Job title")
    company: str = Field(description="Company name")
    location: str = Field(description="Job location (city, state/country or 'Remote')")
    salary_min: Optional[int] = Field(
        default=None,
        description="Minimum salary in USD per year. None if not mentioned."
    )
    salary_max: Optional[int] = Field(
        default=None,
        description="Maximum salary in USD per year. None if not mentioned."
    )
    required_years_experience: Optional[int] = Field(
        default=None,
        description="Minimum years of experience required. None if not specified."
    )
    required_skills: list[str] = Field(
        default_factory=list,
        description="List of required technical skills mentioned in the posting."
    )
    is_remote: bool = Field(description="True if the role is remote or hybrid")
    employment_type: str = Field(
        default="full-time",
        description="Employment type: 'full-time', 'part-time', 'contract', or 'internship'"
    )


class Author(BaseModel):
    """An author of a research paper."""
    name: str = Field(description="Author's full name")
    affiliation: Optional[str] = Field(
        default=None, description="Author's institutional affiliation"
    )


class Citation(BaseModel):
    """A citation reference."""
    title: str = Field(description="Title of the cited work")
    year: Optional[int] = Field(default=None, description="Publication year")


class ResearchPaper(BaseModel):
    """Structured representation of a research paper."""
    title: str = Field(description="Full paper title")
    authors: list[Author] = Field(description="List of authors")
    abstract_summary: str = Field(
        description="One-sentence summary of the abstract"
    )
    year: Optional[int] = Field(default=None, description="Publication year")
    key_contributions: list[str] = Field(
        default_factory=list,
        description="Main contributions or findings of the paper"
    )
    cited_works: list[Citation] = Field(
        default_factory=list,
        description="Papers or works cited in the text"
    )


class CompanyProfile(BaseModel):
    """Structured company profile extracted from text."""
    name: str = Field(description="Company name")
    founded_year: Optional[int] = Field(
        default=None, description="Year the company was founded"
    )
    headquarters: Optional[str] = Field(
        default=None, description="Headquarters city and country"
    )
    employee_count_approx: Optional[str] = Field(
        default=None,
        description="Approximate employee count (e.g., '500-1000', '10,000+')"
    )
    industry: str = Field(description="Primary industry or sector")
    products_or_services: list[str] = Field(
        default_factory=list,
        description="Main products or services offered"
    )
    notable_facts: list[str] = Field(
        default_factory=list,
        description="Interesting or notable facts about the company"
    )


# ---------------------------------------------------------------------------
# Mock LLM that returns pre-crafted JSON matching the schemas above
# ---------------------------------------------------------------------------

class MockStructuredLLM(BaseChatModel):
    """Mock LLM that returns deterministic JSON for demonstration."""

    model_name: str = "mock-structured"

    @property
    def _llm_type(self) -> str:
        return "mock-structured"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        last_content = str(messages[-1].content).lower()

        if "job" in last_content or "engineer" in last_content or "salary" in last_content:
            response = self._job_posting_response()
        elif "paper" in last_content or "research" in last_content or "author" in last_content:
            response = self._research_paper_response()
        else:
            response = self._company_profile_response()

        message = AIMessage(content=response)
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _job_posting_response(self) -> str:
        data = {
            "title": "Senior Machine Learning Engineer",
            "company": "DataFlow Inc.",
            "location": "San Francisco, CA",
            "salary_min": 160000,
            "salary_max": 220000,
            "required_years_experience": 5,
            "required_skills": ["Python", "PyTorch", "MLflow", "Kubernetes", "SQL"],
            "is_remote": True,
            "employment_type": "full-time",
        }
        return json.dumps(data)

    def _research_paper_response(self) -> str:
        data = {
            "title": "Attention Is All You Need",
            "authors": [
                {"name": "Ashish Vaswani", "affiliation": "Google Brain"},
                {"name": "Noam Shazeer", "affiliation": "Google Brain"},
                {"name": "Niki Parmar", "affiliation": "Google Research"},
            ],
            "abstract_summary": (
                "The paper proposes the Transformer architecture, which relies "
                "entirely on attention mechanisms and dispenses with recurrence "
                "and convolutions."
            ),
            "year": 2017,
            "key_contributions": [
                "Introduced the Transformer architecture",
                "Self-attention mechanism for sequence modelling",
                "Parallelisable training vs. RNNs",
                "State-of-the-art results on WMT translation tasks",
            ],
            "cited_works": [
                {"title": "Neural Machine Translation by Jointly Learning to Align and Translate", "year": 2015},
                {"title": "Sequence to Sequence Learning with Neural Networks", "year": 2014},
            ],
        }
        return json.dumps(data)

    def _company_profile_response(self) -> str:
        data = {
            "name": "Anthropic",
            "founded_year": 2021,
            "headquarters": "San Francisco, USA",
            "employee_count_approx": "500-1000",
            "industry": "Artificial Intelligence",
            "products_or_services": [
                "Claude AI assistant",
                "Claude API",
                "AI safety research",
            ],
            "notable_facts": [
                "Founded by former OpenAI researchers",
                "Focus on AI safety and interpretability",
                "Developed Constitutional AI (CAI) training method",
            ],
        }
        return json.dumps(data)


# ---------------------------------------------------------------------------
# Approach A: PydanticOutputParser
# ---------------------------------------------------------------------------

def build_parser_chain(llm: BaseChatModel, schema: type[BaseModel]) -> Any:
    """
    Build an extraction chain using PydanticOutputParser.

    The parser injects format instructions into the prompt telling the LLM
    how to structure its JSON output. The parser then validates and parses
    the LLM's text response into a Pydantic model instance.
    """
    parser = PydanticOutputParser(pydantic_object=schema)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an expert data extraction system. Extract structured "
            "information from the provided text.\n\n{format_instructions}",
        ),
        ("human", "Extract information from the following text:\n\n{text}"),
    ]).partial(format_instructions=parser.get_format_instructions())

    # Chain: prompt -> LLM -> parse text to Pydantic model
    chain = prompt | llm | parser
    return chain


# ---------------------------------------------------------------------------
# Approach B: with_structured_output() (simulated for mock LLM)
# ---------------------------------------------------------------------------

def build_structured_output_chain(llm: BaseChatModel, schema: type[BaseModel]) -> Any:
    """
    Build an extraction chain using with_structured_output().

    In production with a real LLM (e.g., ChatOpenAI), this uses the model's
    native tool-calling API for higher reliability. The LLM returns a
    structured tool call rather than free text.

    For the mock LLM here, we simulate this by parsing the JSON output manually.
    """
    # With a real LLM:
    #   structured_llm = llm.with_structured_output(schema)
    #   chain = prompt | structured_llm
    #
    # Simulated equivalent for mock LLM:
    def parse_json_to_model(text: str) -> BaseModel:
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            # Strip markdown code fences if present
            import re
            match = re.search(r"```(?:json)?\n?(.*?)\n?```", text, re.DOTALL)
            if match:
                data = json.loads(match.group(1))
            else:
                raise ValueError(f"Could not parse JSON from: {text[:200]}")
        return schema(**data)

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a data extraction system. Return structured JSON only."),
        ("human", "Extract information from:\n\n{text}"),
    ])

    chain = prompt | llm | StrOutputParser() | RunnableLambda(parse_json_to_model)
    return chain


# ---------------------------------------------------------------------------
# Demonstrate extraction on sample texts
# ---------------------------------------------------------------------------

JOB_POSTING_TEXT = """
We're hiring a Senior Machine Learning Engineer at DataFlow Inc. to join our
remote-friendly team in San Francisco, CA. The role offers a competitive
salary between $160,000 and $220,000 per year.

Requirements:
  - 5+ years of ML engineering experience
  - Strong Python skills
  - Experience with PyTorch for deep learning model development
  - MLflow for experiment tracking and model management
  - Kubernetes for model deployment
  - SQL for data querying and pipeline work

This is a full-time position with flexibility to work remotely.
"""

RESEARCH_PAPER_TEXT = """
"Attention Is All You Need" (2017) by Ashish Vaswani (Google Brain),
Noam Shazeer (Google Brain), and Niki Parmar (Google Research) introduced
the Transformer architecture. The paper's abstract describes a novel approach
that relies entirely on an attention mechanism, dispensing with recurrence and
convolutions. Key contributions include self-attention for sequence modelling,
fully parallelisable training, and state-of-the-art BLEU scores on WMT 2014
translation benchmarks. The authors build on earlier work including Bahdanau
et al.'s 2015 paper on alignment-based NMT and Sutskever et al.'s 2014
sequence-to-sequence paper.
"""

COMPANY_PROFILE_TEXT = """
Anthropic is an AI safety company founded in 2021 by former OpenAI researchers
including Dario Amodei and Daniela Amodei. Headquartered in San Francisco,
the company employs approximately 500-1000 people. Anthropic's flagship product
is Claude, a large language model assistant available via API and web interface.
The company is notable for its focus on AI safety research and developing
Constitutional AI (CAI), a training methodology designed to make AI systems
more helpful, harmless, and honest.
"""


def run_extraction_demo(approach: str = "parser") -> None:
    """Run all three extraction examples with the specified approach."""
    llm = MockStructuredLLM()

    examples = [
        ("Job Posting", JOB_POSTING_TEXT, JobPosting),
        ("Research Paper", RESEARCH_PAPER_TEXT, ResearchPaper),
        ("Company Profile", COMPANY_PROFILE_TEXT, CompanyProfile),
    ]

    print(f"\nRunning extractions with approach: {approach.upper()}")
    print("=" * 60)

    for name, text, schema in examples:
        print(f"\n--- Extracting: {name} ---")
        print(f"Input text snippet: {text.strip()[:100]}...")

        if approach == "parser":
            chain = build_parser_chain(llm, schema)
        else:
            chain = build_structured_output_chain(llm, schema)

        try:
            result = chain.invoke({"text": text})
            print(f"Extracted type: {type(result).__name__}")
            print(f"Result:\n{result.model_dump_json(indent=2)}")
        except Exception as e:
            print(f"Extraction failed: {e}")


def demonstrate_batch_extraction() -> None:
    """Show batch extraction of multiple texts."""
    llm = MockStructuredLLM()
    chain = build_parser_chain(llm, JobPosting)

    job_texts = [
        "Software engineer role at Acme Corp, $120k-$150k, Python required, remote ok.",
        "Data scientist position at BioTech Labs in Boston, $140k, requires 3 years experience.",
        "ML intern at StartupXYZ, part-time, no salary listed, San Jose CA.",
    ]

    print("\n--- Batch extraction ---")
    results = chain.batch(
        [{"text": t} for t in job_texts],
        config={"max_concurrency": 3},
        return_exceptions=True,
    )

    for i, result in enumerate(results):
        if isinstance(result, Exception):
            print(f"  Job {i+1}: FAILED — {result}")
        else:
            print(f"  Job {i+1}: {result.title} at {result.company} "
                  f"(remote={result.is_remote})")


def show_schema_comparison() -> None:
    """Show what format instructions look like vs. with_structured_output schema."""
    print("\n--- Schema comparison ---")

    parser = PydanticOutputParser(pydantic_object=JobPosting)
    print("PydanticOutputParser format instructions (what goes into the prompt):")
    print(parser.get_format_instructions()[:500], "...\n")

    print("JobPosting JSON schema (what with_structured_output sends to the API):")
    print(json.dumps(JobPosting.model_json_schema(), indent=2)[:500], "...")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Challenge 02: Structured Data Extraction")
    print("=" * 60)

    # Run with PydanticOutputParser approach
    run_extraction_demo(approach="parser")

    # Run with with_structured_output() simulation
    run_extraction_demo(approach="structured")

    # Batch extraction
    demonstrate_batch_extraction()

    # Show what the two approaches look like under the hood
    show_schema_comparison()
