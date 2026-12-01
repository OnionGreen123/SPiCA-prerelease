# Third-party notices

Original contributions use [Apache-2.0](LICENSE). This does not replace
third-party notices or grant rights to models, datasets or upstream additions.
See the [licensing inventory](docs/licensing.md) for scope and unresolved terms.

- **ViDAR:** the base runtime is fetched from
  [thu-ml/vidar](https://github.com/thu-ml/vidar/tree/90117fe817765af53b73466b4052dd76a8a29094)
  at `provenance/upstream.json`'s revision. Its root has no license file at this
  pin. The fetched base
  runtime's distributed-autograd changes are in `patches/vidar-distributed.patch`.
  No new license is asserted for ViDAR additions.
- **Wan:** runtime files retain Alibaba Wan copyright headers. The upstream
  [Wan2.2 Apache-2.0 text](https://github.com/Wan-Video/Wan2.2/blob/main/LICENSE.txt)
  is retained in [licenses/Wan-Apache-2.0.txt](licenses/Wan-Apache-2.0.txt). It
  covers Wan's licensed contributions, not automatically every derivative file.
- **ForgeWM and dependencies:** the isolated snapshot retains its
  [LICENSE](experiments/forge/package/runtime/LICENSE) and
  [NOTICE](experiments/forge/package/runtime/NOTICE), including Wan2.1,
  Matrix-Game 2, Self-Forcing, Causal Forcing and CausVid acknowledgments.
- **Weights and datasets:** hashes and pinned downloads establish identities,
  not license grants. No model weights, benchmark images, GF-Minecraft gameplay,
  SCOPE data or simulator assets are bundled. Small registered source/target
  action arrays are included under Forge case-input directories; this is not a
  redistribution of the gameplay dataset.

Publication maintenance is tracked in Git. Historical extraction hashes refer
to their dated snapshots and are not rewritten to imply byte-identical upstream
origins for subsequently modified files.

- **Native robotics runtime:** the registered `thu-ml/vidar-robotwin` subset
  retains its [MIT license](experiments/idm/runtime/LICENSE). External meshes,
  textures, robot assets and model weights are not included or relicensed.
- **Institutional marks:** the author-affiliation artwork in
  `docs/assets/affiliations/` belongs to the respective institutions. Original
  sources are recorded in `sources.json`; Apache-2.0 does not license these marks.
