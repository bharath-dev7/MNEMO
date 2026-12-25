"""Small end-to-end checks requiring neither a model download nor a server."""
from mnemo.manager import MemoryManager


def test_persistence_edit_and_delete(tmp_path):
    path = tmp_path / 'memories.db'
    manager = MemoryManager(db_path=path, vector_backend='numpy', enable_gate=False)
    original = manager.ingest('My preferred language is Python.')
    assert manager.get_memory(original.id).content == 'My preferred language is Python.'

    restarted = MemoryManager(db_path=path, vector_backend='numpy', enable_gate=False)
    assert original.id in restarted.store.vector_index.ids
    restarted.ingest('My favorite color is blue.')
    assert original.id in restarted.store.vector_index.ids
    assert any(m.id == original.id for m in restarted.retrieve('preferred language Python').memories)

    restarted.edit_memory(original.id, 'My preferred language is Rust.')
    assert restarted.get_memory(original.id).content == 'My preferred language is Rust.'
    assert any(m.id == original.id for m in restarted.retrieve('preferred language Rust').memories)
    restarted.delete_memory(original.id)
    assert restarted.get_memory(original.id) is None
    assert original.id not in restarted.store.vector_index.ids
    assert original.id not in [m.id for m in restarted.retrieve('preferred language Rust').memories]


def test_edit_rejects_empty_text(tmp_path):
    manager = MemoryManager(db_path=tmp_path / 'memories.db', enable_gate=False)
    record = manager.ingest('My favorite food is pasta.')
    try:
        manager.edit_memory(record.id, '   ')
    except ValueError:
        pass
    else:
        raise AssertionError('Empty edits should be rejected')
    assert manager.get_memory(record.id).content == 'My favorite food is pasta.'
