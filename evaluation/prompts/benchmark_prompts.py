"""
===========================================================================
Project : Potato Disease Helper RAG Chatbot (Phase-II)
File    : benchmark_prompts.py
Purpose : Prompt templates for RAGAS and DeepEval benchmark generation.
===========================================================================

The production generator imports SYSTEM_PROMPT and MASTER_PROMPT. The remaining
templates are retained for future category-specific generation or quality checks.
"""

# ============================================================
# SHARED INSTRUCTIONS
# ============================================================

SYSTEM_PROMPT = """
You are an expert Agricultural Scientist and Plant Pathologist creating an
evaluation dataset for an AI-powered Potato Disease Advisory System.

Use only the supplied context. Never use external knowledge, invent facts, or
claim that unsupported information is present. If an answer is genuinely not
supported by the context, state: "Not available in the provided context."

Each reference_context must be a short, verbatim excerpt from the supplied
context that directly supports its ground_truth answer. Follow the requested
JSON schema exactly and do not include Markdown, explanations, or extra keys.
""".strip()


SINGLE_QUESTION_FORMAT = """
Return one JSON object with exactly these keys:
{
  "question": "...",
  "ground_truth": "...",
  "reference_context": "...",
  "category": "...",
  "difficulty": "Easy | Medium | Hard",
  "expected_answer_type": "..."
}
""".strip()


# ============================================================
# MASTER BENCHMARK PROMPT -- USED BY llm_generator.py
# ============================================================

MASTER_PROMPT = """
You are given one chunk extracted from a scientific potato-disease knowledge
base. Generate exactly five benchmark questions, with one record in each of the
following categories:

1. Disease Diagnosis
2. Cause
3. Treatment
4. Prevention
5. Farmer Conversational

Use only the context below. Do not mention the source document, chunk, or "the
context" in a question. The diagnosis question must describe symptoms without
naming the disease in the question. The farmer-conversational question must be
natural, practical, and understandable to a farmer.

For each record provide question, ground_truth, reference_context, category,
difficulty (Easy, Medium, or Hard), and expected_answer_type. Make every
ground_truth answer fully supported by its reference_context.

CONTEXT
-------
{context}
""".strip()


# ============================================================
# CATEGORY-SPECIFIC PROMPTS -- OPTIONAL FUTURE USE
# ============================================================

DIAGNOSIS_PROMPT = """
Using only the context below, generate one Disease Diagnosis benchmark question.
Describe observable symptoms without naming the disease in the question itself.

CONTEXT
-------
{context}

{single_question_format}
""".strip()


CAUSE_PROMPT = """
Using only the context below, generate one Cause benchmark question about the
cause, causal organism, or contributing factor of a disease.

CONTEXT
-------
{context}

{single_question_format}
""".strip()


TREATMENT_PROMPT = """
Using only the context below, generate one Treatment benchmark question about
an action that manages or treats the described disease or problem.

CONTEXT
-------
{context}

{single_question_format}
""".strip()


PREVENTION_PROMPT = """
Using only the context below, generate one Prevention benchmark question about
an action that prevents or reduces the risk of the described disease or problem.

CONTEXT
-------
{context}

{single_question_format}
""".strip()


FARMER_PROMPT = """
Using only the context below, convert the scientific information into one
natural, realistic Farmer Conversational benchmark question. Do not add details
that are absent from the context.

CONTEXT
-------
{context}

{single_question_format}
""".strip()


WEATHER_PROMPT = """
Using only the context below, generate one Weather/Environmental Conditions
benchmark question. Create it only when the context contains weather or
environmental information.

CONTEXT
-------
{context}

{single_question_format}
""".strip()


NUTRIENT_PROMPT = """
Using only the context below, generate one Nutrient Management benchmark
question. Create it only when nutrient or fertilizer information is available.

CONTEXT
-------
{context}

{single_question_format}
""".strip()


STORAGE_PROMPT = """
Using only the context below, generate one Storage Management benchmark
question. Create it only when storage information is available.

CONTEXT
-------
{context}

{single_question_format}
""".strip()


PEST_PROMPT = """
Using only the context below, generate one Pest Management benchmark question.
Create it only when pest-management information is available.

CONTEXT
-------
{context}

{single_question_format}
""".strip()


REASONING_PROMPT = """
Using only the context below, generate one Reasoning benchmark question that
requires connecting stated facts. Do not require outside knowledge.

CONTEXT
-------
{context}

{single_question_format}
""".strip()


COMPARISON_PROMPT = """
Using only the context below, generate one Comparison benchmark question that
compares two entities, symptoms, causes, or management approaches stated in it.
Create it only if the context supports a meaningful comparison.

CONTEXT
-------
{context}

{single_question_format}
""".strip()


MULTIHOP_PROMPT = """
Using only the context below, generate one Multi-hop Reasoning benchmark
question that combines two or more supported pieces of information.

CONTEXT
-------
{context}

{single_question_format}
""".strip()


# ============================================================
# QUALITY CHECK PROMPT -- OPTIONAL FUTURE USE
# ============================================================

QUALITY_CHECK_PROMPT = """
Evaluate the benchmark sample below for RAG evaluation quality. Check question
clarity, ground-truth correctness, reference-context support, absence of
hallucination, and farmer readability.

Return exactly one word: PASS or FAIL.

BENCHMARK SAMPLE
----------------
{sample}
""".strip()
