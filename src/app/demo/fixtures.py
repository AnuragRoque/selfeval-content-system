"""Hand-written lessons used for fault injection, offline demos and tests.

These are fixtures, not generated content. They are deliberate: each one is
built to fail (or pass) a specific, named criterion, so a demo does not depend
on a model happening to make the mistake we want to show.

`GOOD_LESSON` is the reference lesson. It is written to pass every mandatory
deterministic criterion, and the evaluator test suite asserts exactly that. If a
rubric change breaks it, a test fails -- which is the point.
"""

from __future__ import annotations

from copy import deepcopy

from app.models.lesson import GlossaryEntry, Lesson, LessonSection, WorkedExample

GOOD_LESSON = Lesson(
    title="How RAG Helps an AI Answer From Your Own Documents",
    sections=[
        LessonSection(
            heading="What an AI language model is",
            body=(
                "An AI language model is a computer program that writes text. "
                "It works by guessing the next word, again and again. "
                "It learned this skill by reading a very large amount of writing. "
                "That reading period is called training. "
                "Training is slow and costly, so it does not happen often. "
                "When training finishes, the program stops learning. "
                "Its inside settings become fixed. "
                "So the model knows only what it read during training. "
                "It does not read your files. "
                "It does not see today's newspaper. "
                "Think of a student who read many books last year. "
                "The student is clever. "
                "But the student has not seen your school notes. "
                "The student also does not know this morning's news."
            ),
        ),
        LessonSection(
            heading="The problem we need to solve",
            body=(
                "Now imagine you ask that model about your college fee rules. "
                "Those rules live in a file on your college office computer. "
                "The model never read that file. "
                "So it cannot know the answer. "
                "Sadly, the model often does not say I do not know. "
                "Instead it invents an answer that sounds correct. "
                "This invented answer is the real danger. "
                "A student may believe it and act on it. "
                "We need a way to give the model the right paper before it "
                "answers. "
                "We do not want to send it back to school. "
                "We just want it to read the correct page first. "
                "That simple idea is the whole point of the lesson."
            ),
        ),
        LessonSection(
            heading="What RAG means",
            body=(
                "RAG stands for Retrieval-Augmented Generation. "
                "The three words match three steps. "
                "Retrieval means searching and finding useful writing. "
                "Augmentation means adding that writing to your question. "
                "Generation means the model writing the answer. "
                "So RAG is search, then add, then answer. "
                "One point matters more than any other. "
                "RAG does not change the model. "
                "The model's inside settings stay exactly the same. "
                "RAG only changes what the model is given to read. "
                "It is like handing a fixed page to that clever student. "
                "The student does not go back to school. "
                "The student simply reads the page you gave."
            ),
        ),
        LessonSection(
            heading="Getting the documents ready",
            body=(
                "This work happens before anyone asks a question. "
                "First you collect the documents you want covered. "
                "A document is any file with writing in it. "
                "A fee rulebook and a syllabus are both documents. "
                "Next you cut each document into small pieces. "
                "Each small piece is called a chunk. "
                "A chunk is about one or two paragraphs long. "
                "You cut them because a whole book is too big to hand over. "
                "Then you turn each chunk into a long list of numbers. "
                "That list of numbers is called an embedding. "
                "Pieces about similar things get similar lists of numbers. "
                "The numbers stand for the meaning, not the words. "
                "All these number lists are kept in a store built for fast "
                "searching. That store is called an index."
            ),
        ),
        LessonSection(
            heading="What happens when you ask a question",
            body=(
                "Now a real question arrives from a real person. "
                "Your question is turned into a list of numbers too. "
                "The same method is used, so the numbers can be compared. "
                "The system compares your numbers with every stored list. "
                "It picks the few chunks whose numbers are closest. "
                "This searching and picking step is retrieval. "
                "Then the text of those chunks is copied out. "
                "That text is placed next to your question. "
                "This adding step is augmentation. "
                "The model now receives two things together. "
                "It receives the found text and your original question. "
                "The model reads both and writes an answer from them. "
                "That last step is generation. "
                "Nothing about the model itself was changed at any point."
            ),
        ),
        LessonSection(
            heading="Why this order is useful",
            body=(
                "The order of the steps is what makes RAG work. "
                "Searching happens fresh for every single question. "
                "So if you update a document today, tomorrow's answer improves. "
                "You do not repeat the slow, costly training period. "
                "You only replace a file and rebuild its number lists. "
                "That is cheap and it is fast. "
                "It also means the answer can point at its source. "
                "You can show the chunk that the answer came from. "
                "A reader can then check it themselves. "
                "This is why many companies use RAG for their own files. "
                "They keep their documents private and current. "
                "The model stays exactly as the model maker built it."
            ),
        ),
    ],
    worked_example=WorkedExample(
        scenario=(
            "Priya studies in a college in Pune. She wants to know the last "
            "date to pay her hostel fee. The rule sits inside a college PDF "
            "that the AI model has never read."
        ),
        steps=[
            "Before any question, the college PDF is cut into small chunks. "
            "One chunk holds the hostel fee paragraph.",
            "Each chunk is turned into a list of numbers and kept in the index.",
            "Priya types her question: what is the last date to pay hostel fee.",
            "Her question is turned into a list of numbers in the same way.",
            "The system compares the numbers and finds the hostel fee chunk, "
            "because its numbers are closest. This is retrieval.",
            "The text of that chunk is added next to Priya's question. "
            "This is augmentation.",
            "The model reads the chunk and the question, then writes a plain "
            "answer. This is generation.",
        ],
        outcome=(
            "Priya reads: the last date to pay the hostel fee is 15 July, and "
            "a late fee of two hundred rupees applies after that. The answer "
            "came from her own college PDF, not from the model's memory."
        ),
    ),
    glossary=[
        GlossaryEntry(
            term="AI language model",
            plain_meaning=(
                "A computer program that writes text by guessing the next word "
                "again and again."
            ),
        ),
        GlossaryEntry(
            term="training",
            plain_meaning=(
                "The slow period when the program reads a huge amount of "
                "writing and learns its habits. It happens once, before you "
                "use the program."
            ),
        ),
        GlossaryEntry(
            term="training data",
            plain_meaning=("All the writing the program read during that learning period."),
        ),
        GlossaryEntry(
            term="document",
            plain_meaning="Any file that has writing in it, such as a notes file or a report.",
        ),
        GlossaryEntry(
            term="chunk",
            plain_meaning=("One small piece of a document, usually a paragraph or two."),
        ),
        GlossaryEntry(
            term="embedding",
            plain_meaning=(
                "A long list of numbers that stands for the meaning of a piece "
                "of writing. Pieces about similar things get similar lists."
            ),
        ),
        GlossaryEntry(
            term="index",
            plain_meaning=(
                "A store that keeps those lists of numbers so they can be "
                "searched very quickly."
            ),
        ),
        GlossaryEntry(
            term="retrieval",
            plain_meaning=(
                "The searching step that finds the few pieces of writing "
                "closest to your question."
            ),
        ),
        GlossaryEntry(
            term="augmentation",
            plain_meaning=(
                "The step that adds the found writing next to your question "
                "before the program answers."
            ),
        ),
        GlossaryEntry(
            term="generation",
            plain_meaning="The step where the program writes the final answer for you.",
        ),
        GlossaryEntry(
            term="prompt",
            plain_meaning=(
                "Everything that is sent to the program at once. Here it is "
                "the found writing plus your question."
            ),
        ),
        GlossaryEntry(
            term="fine-tuning",
            plain_meaning=(
                "A different method where the program itself is changed by "
                "extra learning. RAG does not do this."
            ),
        ),
        GlossaryEntry(
            term="hallucination",
            plain_meaning=(
                "When the program makes up an answer that sounds right but is not true."
            ),
        ),
    ],
    limitations=[
        "If the search step picks the wrong pieces, the answer will be wrong, "
        "and the model cannot fix that by itself.",
        "The model can still invent details even when the correct writing sits "
        "in front of it.",
        "If your documents are old or wrong, your answers will be old or wrong "
        "in exactly the same way.",
        "Adding a lot of found text costs more and can push your real question "
        "into the background.",
    ],
    key_takeaways=[
        "RAG stands for Retrieval-Augmented Generation.",
        "RAG searches your documents at the moment you ask a question.",
        "The found writing is added to your question before the model answers.",
        "RAG never retrains or changes the model itself.",
        "A wrong search still gives you a wrong answer.",
    ],
)


def clone_good_lesson() -> Lesson:
    """A fresh mutable copy, so fault injectors cannot corrupt the fixture."""
    return deepcopy(GOOD_LESSON)
