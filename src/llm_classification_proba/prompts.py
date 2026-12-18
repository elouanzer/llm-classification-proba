"""Construction of the chat messages sent to the LLM (one call per text)."""

from __future__ import annotations

from dataclasses import dataclass

from openai.types.chat import ChatCompletionMessageParam

from llm_classification_proba.labels import LabelSet
from llm_classification_proba.schema import LABEL_FIELD

SYSTEM_TEMPLATE = """{task_description}

Categories (use the identifier exactly as written):
{categories}

Rules:
- Choose exactly one category, the one that best describes the main intent of the text.
- Answer only with a JSON object of the form {{"{field}": "<identifier>"}}."""

USER_TEMPLATE = """Text to classify:
<text>
{text}
</text>"""


def format_categories(label_set: LabelSet) -> str:
    """Render the bullet list of categories shown in the system prompt."""
    lines = []
    for label in label_set:
        line = f"- {label.slug}: {label.display_name}"
        if label.description:
            line += f" — {label.description}"
        lines.append(line)
    return "\n".join(lines)


@dataclass(frozen=True)
class PromptBuilder:
    """Build the messages for one text.

    The system prompt depends only on the label set, so it is identical for every text, which
    lets servers with prefix caching reuse it.
    """

    label_set: LabelSet
    system_template: str = SYSTEM_TEMPLATE
    user_template: str = USER_TEMPLATE

    def system_prompt(self) -> str:
        """Return the system prompt listing the allowed categories."""
        return self.system_template.format(
            task_description=self.label_set.task_description,
            categories=format_categories(self.label_set),
            field=LABEL_FIELD,
        )

    def build(self, text: str) -> list[ChatCompletionMessageParam]:
        """Return the ``messages`` list for ``text``."""
        return [
            {"role": "system", "content": self.system_prompt()},
            {"role": "user", "content": self.user_template.format(text=text.strip())},
        ]
