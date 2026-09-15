---
version: 1.0.0
---
# AUTHORITATIVE FACT SHEET: Retrieval-Augmented Generation

These are the only facts you may state about RAG. They are curated and reviewed
by a human. Where your own knowledge disagrees with this sheet, this sheet wins.
Do not add facts that are not here or directly implied here.

## What a language model is
- An AI language model is a computer program that predicts likely next words.
- It learned patterns from a very large amount of text during a slow, expensive
  process called training.
- After training ends, its internal settings are fixed. It does not keep
  learning from the questions people ask it.

## The problem
- A model only knows what was in its training text.
- It does not know your private files, your company's documents, or anything
  that happened after training finished.
- When asked about something it does not know, a model often invents a
  confident-sounding but wrong answer.

## What RAG is
- RAG stands for Retrieval-Augmented Generation.
- RAG does not change the model. It changes what the model is given to read.
- When a question arrives, the system searches a collection of documents,
  finds the most relevant pieces of text, and places that text next to the
  question before the model answers.

## What RAG is NOT
- RAG does NOT retrain the model.
- RAG does NOT fine-tune the model.
- RAG does NOT change the model's internal settings or weights.
- The model does NOT permanently remember the documents. Each question starts
  fresh.
- RAG does NOT guarantee correct answers.

## The pipeline, in order
1. **Collect documents.** Gather the files you want the system to know about.
2. **Split into chunks.** Cut each document into small pieces, roughly a few
   paragraphs each, because a whole book is too large to hand to the model.
3. **Make embeddings.** Turn each chunk into a long list of numbers. Chunks
   about similar things get similar lists of numbers. The numbers capture
   meaning; they are not the original words.
4. **Store them.** Keep the lists of numbers in a store built for fast
   searching, called an index.
5. **Question arrives.** The user's question is turned into a list of numbers
   the same way.
6. **Retrieval.** The system compares the question's numbers with the stored
   numbers and picks the few chunks whose numbers are most similar.
7. **Augmentation.** The text of those chunks is added to the question. The
   model now receives: the found text, plus the original question.
8. **Generation.** The model reads both and writes an answer based on the text
   it was given.

## Limitations
- If the search step picks the wrong chunks, the answer will be wrong. The
  model cannot fix a bad search.
- The model can still invent details, even with good text in front of it.
- If the documents are out of date or wrong, the answers are out of date or
  wrong.
- Long passages of found text cost more and can crowd out the question.
- Splitting documents badly can cut an idea in half, so neither piece makes
  sense on its own.

## Vocabulary you may use, with plain meanings
- **document**: a file with writing in it, like a PDF, a note or a web page.
- **chunk**: one small piece of a document.
- **embedding**: a long list of numbers that stands for the meaning of a piece
  of text.
- **index**: a store of those number-lists arranged for fast searching.
- **retrieval**: the searching step that finds the most useful chunks.
- **augmentation**: adding the found text to the question.
- **generation**: the model writing the answer.
- **prompt**: everything sent to the model, which here is the found text plus
  the question.
