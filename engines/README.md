# Engines

Two engines sit on top of [libtrioxide](../libtrioxide/README.md):

- **Arsenic** aims at strong play at high depth and long time controls. It favors a fuller evaluation and careful search.
- **Ratsbane** targets blitz and bullet. It favors fast move decisions, cheap evaluation, and time handling that survives low clock budgets.

Both engines use the shared engine pipeline from libtrioxide. Their differences live in this tree: weights, search values, evaluation terms, time management, and engine-specific heuristics.

## Build

```bash
./build.sh arsenic     # build only Arsenic
./build.sh ratsbane    # build only Ratsbane
./build.sh             # build everything
```

Binaries are written to `build/arsenic/arsenic` and `build/ratsbane/ratsbane`.
