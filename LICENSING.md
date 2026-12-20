# Licensing

Copyright © 2026 Ivan K (aka srose69 and srs6901) for the original
OptiQ project and its fork contributions from the first commit onward.

| Material | License |
|---|---|
| Ivan K's modifications to files taken from llama.cpp or ggml | [MITNC-1.0](licenses/LicenseRef-MITNC-1.0.txt) |
| Ivan K's original OptiQ files, including tools, build scripts, recipes and non-mathematical project documentation | [OptiQ-RG-1.0](licenses/LicenseRef-OptiQ-Restricted-1.0.txt), Sections 1 and 2 |
| Ivan K's original mathematical exposition in documentation, comments and docstrings | [OptiQ-RG-1.0](licenses/LicenseRef-OptiQ-Restricted-1.0.txt), Sections 1 and 3 |
| Material carried over from llama.cpp, ggml or other third parties | [MIT](licenses/MIT-ggml.txt) or the applicable third-party license |

## Fork and OptiQ contributions

The upstream reference is llama.cpp revision
[`8e821c7`](https://github.com/ggml-org/llama.cpp/commit/8e821c7292c94a291e9b8e8ae4b4bf0debcb0e5b).
The [fork changes](docs/upstream-changes.md) cover the llama.cpp runtime,
graph builders, ggml and the inherited tools. In inherited source files,
including the chat UI, the MITNC header applies to Ivan K's
modifications. The upstream portions retain their copyright notices and
licenses, including material imported later. Copies already received
under earlier license grants remain subject to those grants. Third-party
assets, including the Exa icon bundled with the chat UI, stay under
their own terms.

OptiQ-RG-1.0 covers original files under `tools/optiq/` and elsewhere
in the tree, including `build.sh` and `src/models/optiq-cut.h`. For
original material that cannot carry a header without changing its
contents, the license notice is in the adjacent `.license` file.
The complete `optiq-quality` tool in `tools/optiq/quality/`, its
plotting script, tests, built-in prompt set and
[documentation](docs/optiq-quality.md) are original work by Ivan K.

OptiQ-RG-1.0 applies the eligibility and onward-transfer restrictions
in Section 2 of MITNC-1.0 to original code and mathematical exposition.
The standard build includes OptiQ code under OptiQ-RG-1.0 and fork
modifications under MITNC-1.0. Inherited code in that build retains its
upstream licenses.

## Mathematical material and recovered code

Section 3 of OptiQ-RG-1.0 covers the author's original mathematical exposition,
including the objectives, search and output groups in the README and
the mathematical explanations in `docs/`. Markers identify passages in
documentation and source. Where there is no separate written
description, the grant applies to the author's mathematical comments
and docstrings. Where documentation, comments and docstrings do not
state a method, the same grant covers the author's copyrightable
mathematical exposition that can be clearly reconstructed from the
implementation. Incidental mathematical comments and docstrings may
travel with source code on the terms in Section 3.

The applicable source-code license governs protected implementation
material reproduced through decompilation or in a clean-room project
when that reproduction requires permission. Section 3 governs the
original mathematical exposition. Independent
implementation of the underlying mathematical method and statutory
exceptions remain governed by applicable law.

For alternative software terms, commercial redistribution of marked
mathematical commentary, or distribution of adapted commentary, open a
pull request adding your proposed entry to [GRANTS.md](GRANTS.md).
You can discuss the request in an issue before submitting the pull request.
Approved entries identify the recipient and the scope of the exception.
