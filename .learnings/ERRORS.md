## [ERR-20260608-001] pip_install_structlog

**Logged**: 2026-06-08T00:00:00Z
**Priority**: low
**Status**: pending
**Area**: backend

### Summary
Installing `structlog` into the system Python failed because the environment is externally managed.

### Error
```text
error: externally-managed-environment
```

### Context
- Command attempted: `python -m pip install 'structlog>=25.0,<26.0'`
- The repo uses Poetry metadata, so the dependency should be declared in `pyproject.toml` and installed through the project environment.

### Suggested Fix
Use the project dependency manager or an isolated virtual environment instead of mutating the system Python.

### Metadata
- Reproducible: yes
- Related Files: pyproject.toml

---

## [ERR-20260608-002] uv_dependency_solve

**Logged**: 2026-06-08T00:00:00Z
**Priority**: medium
**Status**: resolved
**Area**: backend

### Summary
The API test dependency solve failed because `celery[redis]==5.6.3` is incompatible with `redis==8.0.0`.

### Error
```text
Because celery[redis]==5.6.3 depends on kombu[redis] and kombu[redis] requires redis<6.5, redis==8.0.0 is unsatisfiable.
```

### Context
- Command attempted: isolated `uv run` with the project API dependencies.
- The conflict is for the Python Redis client package, not the Redis server image.

### Suggested Fix
Keep the Python `redis` client constrained to Celery's supported range.

### Metadata
- Reproducible: yes
- Related Files: pyproject.toml

### Resolution
- **Resolved**: 2026-06-08T00:00:00Z
- **Notes**: Changed `redis` dependency to `>=5.0.3,<6.5`.

---
