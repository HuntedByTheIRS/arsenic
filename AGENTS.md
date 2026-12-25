# Agent guidelines

## Project layout

- `libtrioxide/` is the shared low-level library. It owns board representation, move generation, search, evaluation, tablebases, UCI plumbing, and other core engine code. Engines pass in their own values and get a struct back.
- `engines/arsenic/` is the depth and long-time-control engine.
- `engines/ratsbane/` is the blitz and bullet engine.
- `axcp/` is the compressed position storage library, CLI, format specification, model, and tests.
- `scent/` holds the SCENT evaluator format specification and, as work lands, its code and tests.
- `tact/` holds the TACT evaluator format specification, library, CLI, and tests.
- `build.py` generates `build/build.ninja` from the component `sub-build.py` scripts and runs Ninja. Do not edit `build/` by hand; it is regenerated on every build.

## Build system

- All builds go through `python3 build.py` (use `python` on Windows). Do not add CMake or Meson.
- Project version is the `VERSION` variable at the top of `build.py`. It reaches C++ as `TRIOXIDE_VERSION` and is shown at the top of `README.md`.
- CLI surface: `--release`, `--sanitizers`, `--native`, `--check`, `test`, `arsenic`, `ratsbane`, `datagen`, `axcp`, `scent`, `tact`, `net`, `-jN`, `--jobs=N`, `clean`. Debug is the default mode. Flags combine.
- `--check` is syntax/warning checking only (`-Werror -fsyntax-only`, builds nothing). `test` builds and runs tests; `--check test` does both.
- `-jN` / `--jobs=N` sets the Ninja job count through `buildstd/jobs.py`.
- Sub-builders discover `*.cpp` files automatically, so new source files need no registration.
- Use `EXTRA_CXXFLAGS` and `EXTRA_LDFLAGS` for one-off flags instead of editing rules.
- Keep the build scripts cross-platform: use the Python standard library, `pathlib`, and `subprocess`, not POSIX-only shell tools, so they run on Windows, macOS, and Linux. Network downloads and hashing use `urllib` and `hashlib`.
- If a builder script (`build.py`, any `sub-build.py`, or shared plumbing) grows past 300 lines, move flag handling, helpers, and anything sizeable into a `buildstd/` module and keep the entry point thin. Self-contained flag subsystems belong in `buildstd/` from the start.
- Keep generated files out of git. `build/` is ignored.

## Code conventions

- C++23, compiled with `-Wall -Wextra -Wpedantic`. Fix warnings instead of suppressing them.
- Put libtrioxide headers under `libtrioxide/include/trioxide/` and include them as `"trioxide/...hpp"`.
- Put engine headers under `engines/<name>/include/<name>/` and include them as `"<name>/...hpp"`.
- Engine-specific code lives under that engine's `src/`. Shared logic belongs in libtrioxide.
- Follow `STYLEGUIDE.md` for naming, formatting, and file layout.
- Each engine may define `-DARSENIC` or `-DRATSBANE`; use that for engine-specific behavior rather than forking shared code.
- Keep modules inside their topic directory (`bitboard/`, `movegen/`, `search/`, and so on). Do not create catch-all `misc` files.
- Use subsystem namespaces: `trioxide::<subsystem>::*` for libtrioxide (for example `trioxide::bitboard`, `trioxide::zobrist`, `trioxide::util`). Shared types live in `trioxide::types`, and non-chess helpers go in `trioxide::util`.

## Tests and verification

- Tests are `*.cpp` files in `libtrioxide/tests/`, `engines/<name>/tests/`, `axcp/tests/`, `scent/tests/`, or `tact/tests/`. Each is built and run by `python3 build.py test`.
- Run `python3 build.py --check` and `python3 build.py test` before claiming a change works. Check with `python3 build.py --sanitizers test` when touching bit arithmetic or memory handling.
- Perft counts are the ground truth for move generation changes. Report the position and node counts you checked.
- Use debug builds (the default) when debugging, and `--release --native` when measuring speed for Ratsbane.

## Writing and prose

These rules come from the Humanizer skill and apply to READMEs, docs, comments, commit messages, PR descriptions, and status reports.

- Write plain statements with a subject and verb. Prefer `is`, `are`, and `has` over "serves as", "stands as", "represents", "features", or "boasts".
- No em dashes. Use commas, colons, or periods.
- No bold-header bullet lists (`- **Speed:** ...`). Write prose or plain bullets.
- No emojis, no curly quotes, and no title case in headings. Use sentence case headings.
- Cut fake depth: `-ing` tails (highlighting, ensuring, reflecting, showcasing), significance claims (pivotal, testament, underscores its importance), and "challenges and future prospects" sections.
- No promotional language: vibrant, rich, seamless, groundbreaking, powerful, nestled, in the heart of, must-visit, stunning.
- No vague authorities ("experts argue", "observers have noted", "industry reports"). Name the source, or drop the claim.
- No negative parallelisms ("It's not just X; it's Y") and no trailing negations ("... no guessing"). Write the clause directly.
- No rule-of-three padding or synonym cycling. Say the thing once.
- No signposting ("Let's dive in", "Here's what you need to know", "Now let's look at"). Start with the point.
- No rhetorical question answered immediately, and no clipped dramatic fragments or poster-slogan closers.
- No filler ("in order to", "due to the fact that", "at this point in time", "it is important to note"), no stacked hedging ("could potentially be argued"), and no generic upbeat conclusions ("the future looks bright").
- No chatbot artifacts ("Great question", "I hope this helps", "Let me know if...", "You're absolutely right").
- No knowledge-cutoff disclaimers ("as of my last update", "based on available information").
- No reassurance kickers ("And that's okay", "You're not alone").
- No forced or decorative metaphors. Use literal wording.
- No adverb sentence openers (Interestingly, Importantly, Notably, Crucially, Essentially, Ultimately) and no habitual "So," "Look," or sentence-initial "And"/"But".
- Have a real voice: vary sentence length, state opinions and uncertainty plainly, and use specifics (numbers, file paths, measured results) instead of vague adjectives.
- Before finishing, reread the text and ask what makes it obviously AI-generated. Remove those tells and rewrite once more.

## Commits

- Commit changes often, one logical change per commit.
- A series of commits does not have to compile at every step. Only the last commit in the chain must compile, unless it has a good reason not to.
- Update `CHANGELOG.md` with user-visible changes, including the commit hash once known.
- Do not push or rewrite history unless asked.

## Scope

- Keep changes focused. Do not reformat files you did not otherwise touch.
