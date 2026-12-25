# MNEMO

MNEMO is an experimental Python memory library. It stores text in SQLite and finds potentially relevant memories using local vector search. A separate application can add those memories to a language model's prompt. It does not increase a model's actual context-window size.

The memory page lets you add, view, correct, and delete memories on your computer. It is not an AI chat. No model download is required for the page or tests.

## How it works

1. You add a memory, such as "My favorite language is Python."
2. MNEMO saves the text and a numerical representation in a local SQLite database.
3. When an application asks a question, MNEMO searches and returns potentially relevant memories.
4. The application can include those memories in a prompt to a language model. A model connection must be set up separately.

Start with the [beginner's guide](docs/MNEMO_Beginners_Guide.docx) for a detailed walkthrough and a file-by-file reference.

## Start the memory page on Windows

Install Python 3.10 or later and Git, then open PowerShell:

```powershell
git clone https://github.com/bharath-dev7/MNEMO.git
cd MNEMO
py -m venv .venv
.\.venv\Scripts\python -m pip install -e .
.\.venv\Scripts\python -m mnemo.memory_page
```

Open http://127.0.0.1:8765/ in a browser. Stop with Ctrl+C. The server listens only on your computer. Memories are stored in `mnemo.db` in the current directory. Select another file or port with `--db my-memories.db --port 8766`.

Manually entered memories bypass the automatic ingestion gate. Editing corrects a record in place and does not preserve its prior text. Deletion is permanent; older records may still refer to a deleted record. Back up your database before making changes you may need to undo.

## Python example

```python
from mnemo import MemoryManager

manager = MemoryManager(db_path='example.db', vector_backend='numpy', enable_gate=False)
saved = manager.ingest('My favorite programming language is Python.')
for memory in manager.retrieve('What programming language do I like?').memories:
    print(memory.content)
manager.edit_memory(saved.id, 'My favorite programming language is Rust.')
manager.delete_memory(saved.id)
```

The default offline embedding uses character patterns. It is lightweight, but is not a trained semantic model and can miss paraphrases. Existing databases must use the same embedding model and vector dimensions that created them; use a new database when changing models.

## Tests

```powershell
.\.venv\Scripts\python -m pip install pytest
.\.venv\Scripts\python -m pytest
```

Some optional index tests require `pip install -e ".[ann]"`. Passing tests does not establish production readiness or real-model answer quality.

## Limitations

- The local-model report did not test a running Ollama model. Real model answer quality and token savings have not been independently established.
- Retrieval and memory updates can be wrong. Review stored memories before relying on them.
- Optional cloud adapters send data to their provider. The memory page uses local storage and no cloud adapter.
- Existing benchmark reports are exploratory. Their conclusions and figures should be reviewed together; the reported sqlite-vec timings do not consistently beat NumPy.
- The `engine/` directory is a legacy parallel package; `mnemo/` is used by the page.

MIT License.

## With and without MNEMO

This comparison describes possible behavior, not measured improvements. A baseline application may have its own memory system.

| Question | Without a memory layer | With MNEMO integrated |
| --- | --- | --- |
| What happens to a fact from an earlier session? | The model may not receive it unless the application supplies it again. | The application can store it in SQLite and retrieve it later. |
| What is sent with a new question? | The application might send recent chat history or just the question. | It can add selected memories to the prompt. |
| Does the model's context window get bigger? | No. | No. The selected text still uses part of the existing window. |
| Are correct answers guaranteed? | No. | No. Retrieval can miss relevant information or include outdated information. |
| Is the AI model included? | Depends on the application. | No model is required for the memory page; a chat application needs a separate model. |
| Are token savings proven? | Depends on the application. | Not yet established against a real model and consistent baseline. |
