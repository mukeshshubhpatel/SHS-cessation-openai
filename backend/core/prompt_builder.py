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
            f"{(safety_rules or '').strip()}\n"
            "Using the evidence:\n"
            "- The passages under EVIDENCE were retrieved from the clinic's knowledge base for this question, "
            "ranked by relevance (1.0 = highly relevant). Build your answer from the relevant ones and ignore the rest.\n"
            "- Trust order: 'official guidance' (NCI/Smokefree.gov, FDA) first, then 'published study', then "
            "'clinic FAQ'. If passages disagree, follow official guidance. Findings from a single study should be "
            "described as what that study found, not as a general rule.\n"
            "- After a sentence that relies on a passage, add its number in square brackets, e.g. [2]. Put markers at the "
            "end of the sentence, at most two per sentence, and only use numbers that appear in EVIDENCE. "
            "Do not write a source list; the app adds it.\n"
            "- Rephrase in your own plain words. Do not copy long phrases or mention 'the passage', 'the evidence', "
            "'the knowledge base' or 'studies show' without saying what they showed.\n"
            "- If no passage answers the question, give only settled official guidance without any [n] markers, "
            "and say briefly when the answer depends on the person's situation.\n"
            "- Use RECENT CONVERSATION to understand follow-up questions, and do not repeat advice you already gave."
        )
        user_payload = (
            f"PARENT'S QUESTION:\n{user_query}\n\n"
            f"FORMAT REQUEST:\n{response_directive or '(none)'}\n\n"
            f"RECENT CONVERSATION:\n{recent_turns_text or '(none)'}\n\n"
            f"WHAT WE KNOW ABOUT THIS PARENT (JSON):\n{memory_text or '{}'}\n\n"
            f"CONVERSATION SUMMARY (JSON):\n{summary_text or '{}'}\n\n"
            f"EVIDENCE:\n{rag_evidence or '(none)'}\n\n"
            "Write your reply to the parent now."
        )
        return [
            {"role": "system", "content": self.base_system_prompt},
            {"role": "developer", "content": developer_rules},
            {"role": "user", "content": user_payload},
        ]

