# Licensing inventory

The maintainers selected Apache-2.0 for this project's original contributions
on 2026-11-25. [LICENSE](../LICENSE), [NOTICE](../NOTICE) and
[CITATION.cff](../CITATION.cff) provide the project metadata.

| Component | Evidence retained | Scope |
|---|---|---|
| Original attack/baseline code, public wrappers, tests and documentation | Root LICENSE and Git provenance | Apache-2.0 for the maintainers' contributions |
| Forge runtime snapshot | `experiments/forge/package/runtime/LICENSE` and `NOTICE` | Retain the upstream Apache-2.0 text and its dependency notices |
| Wan-derived runtime code | Original file headers; `licenses/Wan-Apache-2.0.txt` | Upstream Wan Apache-2.0 contributions only |
| ViDAR-specific additions, including the robustness runtime snapshot | Pinned upstream revision and extraction SHA records | **Unresolved:** no root license file or README grant was found at the pinned revision |
| VPH loss source | `licenses/VPH-Apache-2.0.txt`, `licenses/VPH-ATTRIBUTIONS.txt` and pinned source hash | Upstream Apache-2.0, retain notices |
| Native RoboTwin replay subset | `experiments/idm/runtime/LICENSE` and extraction hashes | Upstream MIT; assets remain external |
| Pinned model weights, benchmark images, gameplay and simulator assets | Model/input SHA manifests and upstream references | Separate terms; these assets are not granted a project license |

The ViDAR pin is
[`90117fe817765af53b73466b4052dd76a8a29094`](https://github.com/thu-ml/vidar/tree/90117fe817765af53b73466b4052dd76a8a29094).
Its root inventory and README were checked on 2026-11-25. A public repository
without a license is not evidence of an Apache-2.0 grant for its additions.
Do not overwrite third-party headers or infer rights from the underlying Wan
license. Obtain an applicable upstream grant or replace the affected snapshot
with an authorized distribution before presenting the entire repository as
unrestricted open source.

This inventory records observed notices and distribution boundaries. A license
selection for original work does not certify every historical branch or external
asset. Git history and older tags retain their own provenance and must be included
in the final visibility review.
