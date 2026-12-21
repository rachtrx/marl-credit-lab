# External sources and attribution

| Component | Source | Pinned revision | In this repo |
| --- | --- | --- | --- |
| STAS model and Alice and Bob environment | https://github.com/zowiezhang/STAS | `631272534ac7618d479971054d41e9d9b23ad866` | External checkout only |
| TAR² model and MAPPO code | https://github.com/AdityaKapoor74/MARL_Agent_Temporal_Credit_Assignment | `883173c04df31c06530d92aace647a5d5e11f7a9` | External checkout only |
| Level-Based Foraging | https://github.com/uoe-agents/lb-foraging | `1252b558168edf0fe35900a88049d0c234e720d6` | External checkout only |
| AREL | https://github.com/baicenxiao/AREL | Unpinned; not integrated | No source copied |

STAS is by Sirui Chen, Zhaowei Zhang, Yaodong Yang and Yali Du. TAR² is by Aditya Kapoor and collaborators. AREL is by Baicen Xiao, Bhaskar Ramasubramanian and Radha Poovendran. Cite the original papers when using their methods in research outputs.

The inspected STAS and TAR² repositories did not show a license file. Attribution alone is not permission to republish their source in this public repository. `setup_sources.sh` fetches exact upstream revisions for local research use and does not add them to Git. The original AREL repository identifies an MIT license; its implementation is not yet wired into this experiment workspace. Check each source's license and dependencies before adding or distributing code. The old local TAR² checkout had uncommitted explanatory comments; the external checkout here uses the pinned upstream revision.

This repo records its own experiment integrations and viewer. It does not claim that every method in the proposal is runnable or comparable under one training loop.
