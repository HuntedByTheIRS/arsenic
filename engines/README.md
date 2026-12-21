# Engines

Two engines sit on top of [libtrioxide](../libtrioxide/README.md):

- **Arsenic** aims at strong play at high depth and long time controls. It favors a fuller evaluation and careful search.
- **Ratsbane** is the research and experimental engine. It starts from Arsenic's evaluation profile and exposes runtime scales and candidate ideas that are tested before Arsenic adopts them.

Both engines use the shared engine pipeline from libtrioxide. Their differences live in this tree: evaluation profiles, experiment options, and entry points.

## Build

```bash
python3 build.py arsenic     # build only Arsenic
python3 build.py ratsbane    # build only Ratsbane
python3 build.py             # build everything
```

Binaries are written to `build/arsenic/arsenic` and `build/ratsbane/ratsbane`.
