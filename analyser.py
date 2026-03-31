import os
import json
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def classify_document(text: str) -> str:
    """
    Classifies the document into one of several business types.
    This changes how the analysis prompt is framed.
    """
    prompt = f"""You are a document classification assistant.

Classify the following document into EXACTLY ONE of these categories:
- Contract / Legal Agreement
- Financial Report / Budget
- Strategy / Business Plan
- Project Brief / Scope of Work
- Research / Technical Report
- Meeting Minutes / Notes
- Policy / Procedure Document
- Other Business Document

Reply with ONLY the category name. Nothing else.

Document (first 500 words):
{" ".join(text.split()[:500])}
"""
    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=20
        )
        return response.choices[0].message.content.strip()
    except Exception:
        return "Business Document"


def analyse_document(text: str, doc_type: str) -> dict:
    """
    Runs the full consulting-style analysis on the document.
    Returns a structured dictionary of findings.
    """

    # Tailor the risk focus based on document type
    risk_context = {
        "Contract / Legal Agreement":        "focus on liability clauses, ambiguous terms, missing protections, and unfavourable conditions",
        "Financial Report / Budget":         "focus on budget overruns, unusual variances, cash flow concerns, and missing line items",
        "Strategy / Business Plan":          "focus on unrealistic assumptions, market risks, resource gaps, and competitive threats",
        "Project Brief / Scope of Work":     "focus on scope creep risks, unclear deliverables, missing timelines, and resource constraints",
        "Research / Technical Report":       "focus on methodology limitations, data gaps, unvalidated claims, and generalisation risks",
        "Meeting Minutes / Notes":           "focus on unassigned actions, unresolved decisions, and missing follow-ups",
        "Policy / Procedure Document":       "focus on ambiguous language, compliance gaps, and enforcement weaknesses",
        "Other Business Document":           "focus on unclear objectives, missing context, and unsubstantiated claims",
    }.get(doc_type, "focus on any material risks, concerns, or issues")

    prompt = f"""You are a senior management consultant reviewing a client document.

Document type: {doc_type}

Your task is to produce a structured consulting analysis. You must respond ONLY with a valid JSON object — no preamble, no explanation, no markdown formatting, no code blocks. Just raw JSON.

The JSON must follow this exact structure:
{{
  "executive_summary": "A 3-4 sentence plain-English summary of what this document is, what it covers, and its overall purpose. Write as if briefing a senior partner who has not read it.",
  "key_points": ["Point 1", "Point 2", "Point 3", "Point 4", "Point 5"],
  "risks": ["Risk 1", "Risk 2", "Risk 3"],
  "recommended_actions": ["Action 1", "Action 2", "Action 3"],
  "analyst_notes": "1-2 sentences on the overall quality and completeness of this document, and what additional information would strengthen the analysis."
}}

Rules:
- key_points: exactly 5 items, each a specific insight from the document (not generic)
- risks: 2-4 items, {risk_context}. If no material risks exist, return an empty array []
- recommended_actions: 3 specific, actionable next steps for someone acting on this document
- analyst_notes: honest assessment of document quality and AI analysis limitations
- Be specific — avoid vague statements like "review carefully" or "consider implications"
- Write in professional consulting language — clear, direct, confident

Document text:
{text}
"""

    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=1000
        )

        raw = response.choices[0].message.content.strip()

        # Strip markdown code blocks if model wraps in them anyway
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        raw = raw.strip()

        result = json.loads(raw)

        # Validate expected keys exist
        required = ["executive_summary", "key_points", "risks", "recommended_actions", "analyst_notes"]
        for key in required:
            if key not in result:
                result[key] = "Not available" if isinstance(result.get(key), str) else []

        return result

    except json.JSONDecodeError as e:
        return {"error": f"Could not parse AI response as JSON: {str(e)}. Try again."}
    except Exception as e:
        return {"error": str(e)}