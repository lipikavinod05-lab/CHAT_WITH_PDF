import ollama

def build_prompt(question, relevant_chunks):
    context = "\n\n".join(relevant_chunks)

    prompt = f"""You are a helpful assistant that answers questions 
based ONLY on the provided context from a PDF document.
If the answer is not in the context, say 
"I couldn't find that in the document."
Do not use any outside knowledge.

CONTEXT FROM PDF:
{context}

QUESTION:
{question}

ANSWER:"""
    return prompt


def get_answer(question, relevant_chunks):
    prompt = build_prompt(question, relevant_chunks)

    response = ollama.chat(
        model="gemma3:1b",
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return response["message"]["content"]