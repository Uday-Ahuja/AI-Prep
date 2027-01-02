import ollama
from retrieve import retrieve

SYSTEM = """Answer using ONLY the sources provided.
Cite sources after each claim, like [1].
If the sources do not contain the answer, reply exactly: not in the notes"""

def ask(question, k=5):
    hits = retrieve(question, k)
    context = "\n\n".join(f"[{i}] {h['text']}" for i, h in enumerate(hits, 1))
    res = ollama.chat(
        model="llama3.2:3b",
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Sources:\n{context}\n\nQuestion: {question}"},
        ],
        options={"temperature": 0},
    )
    return res["message"]["content"], hits

if __name__ == "__main__":
    while question := input("\nQuestion (Enter to quit): ").strip():
        answer, hits = ask(question)
        print(f"\n{answer}\n\nRetrieved:")
        for i, h in enumerate(hits, 1):
            print(f"[{i}] {h['file']} | {h['heading']}")