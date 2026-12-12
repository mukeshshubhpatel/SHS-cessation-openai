from typing import Dict, List


class PromptBuilder:
    """Composes role-separated chat messages from layered context."""

    def __init__(self, base_system_prompt: str):
        self.base_system_prompt = base_system_prompt.strip()

    def build_messages(
        self,
        safety_rules: str,
        user_query: str,
        response_directive: str,
        recent_turns_text: str,
        summary_text: str,
        memory_text: str,
        rag_evidence: str,
        followup_link: str,
    ) -> List[Dict[str, str]]:
        developer_rules = (
            "Follow these rules strictly:\n"
            f"{(safety_rules or '').strip()}\n"
            "- When RAG evidence is provided, build the answer from it: use its facts, numbers and advice, "
            "and cite the matching source number in square brackets after each claim, e.g. [1] or [2][3].\n"
            "- Do not cite a number that is not in the evidence, and do not add a source list (the app adds it).\n"
            "- If the evidence does not cover part of the question, say so briefly and give only widely "
            "accepted CDC/NHS/WHO guidance for that part, without a citation.\n"
            "- Keep tone empathetic and practical. Answer the actual question first; do not lecture on "
            "unrelated topics."
        )
        user_payload = (
            f"User query:\n{user_query}\n\n"
            f"Response directive:\n{response_directive or '(none)'}\n\n"
            f"Recent turns:\n{recent_turns_text or '(none)'}\n\n"
            f"Rolling summary JSON:\n{summary_text or '{}'}\n\n"
            f"User memory JSON:\n{memory_text or '{}'}\n\n"
            f"Follow-up anchor:\n{followup_link or '(none)'}\n\n"
            f"RAG evidence:\n{rag_evidence or '(none)'}\n\n"
            "Write the best possible final answer now."
        )
        return [
            {"role": "system", "content": self.base_system_prompt},
            {"role": "developer", "content": developer_rules},
            {"role": "user", "content": user_payload},
        ]

