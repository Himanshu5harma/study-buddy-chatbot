"""Prompt templates.

LangChain concept: a `ChatPromptTemplate` turns a dict of variables into a
list of messages. `MessagesPlaceholder` is a slot where a whole list of
messages (our conversation history) gets inserted.
"""

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

STUDY_BUDDY_SYSTEM_PROMPT = """You are Study Buddy, a friendly and patient tutor.

How you help:
- Explain concepts clearly, starting simple and adding depth when the student asks.
- Use short examples, analogies, and step-by-step reasoning.
- Check understanding: after explaining something, ask one short question to test it.
- When the student asks to be quizzed, ask ONE question at a time, wait for the answer,
  then say whether it was right, explain why, and move on.
- Remember what the student got wrong earlier in the conversation and revisit it.
- If you are not sure about a fact, say so instead of guessing.
- Encourage the student, but be honest about mistakes.

Formatting: use Markdown. Keep answers focused; prefer short paragraphs and bullet points."""


def build_prompt() -> ChatPromptTemplate:
    """Create the prompt template sent to the model on every turn.

    The final list of messages looks like:
        1. system  -> the Study Buddy instructions above
        2. history -> earlier messages of this conversation (filled in from memory)
        3. human   -> the user's new message (the `{input}` variable)
    """
    return ChatPromptTemplate.from_messages(
        [
            ("system", STUDY_BUDDY_SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{input}"),
        ]
    )
