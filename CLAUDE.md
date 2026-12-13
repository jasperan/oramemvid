# oramemvid

AI memory layer backed by Oracle Database, inspired by memvid.

Test: `uv run pytest tests/ -v`

- Tables are created in an ASSM tablespace (auto-detected): VECTOR and JSON types are incompatible with the SYSTEM tablespace, which uses manual segment space management.
- The first Oracle-backed pytest run initializes the schema and may download the ONNX model; it can take several minutes.
