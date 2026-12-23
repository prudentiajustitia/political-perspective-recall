# Source provenance

The repository combines the retained eight-pair study with the supplied later
analysis scripts, lookup order and completed human annotation sheet. Historical
archives, older manuscripts, the 45-pair expansion, local environments and private
audit records are excluded.

- Raw generation/judgment logs, topics and reference perspectives preserve the
  retained study inputs. Their hashes are in `data/input_checksums.json`.
- The completed 320-row human annotation sheet is byte-identical to the supplied
  version. Exact output matching reconstructs its sample keys. Its version
  history and the explicit later-label mask are documented in the data card.
- The original full-output ordering is preserved separately so the recovered
  imputation scripts consume seeded random draws in the original order.
- Recovered analysis scripts retain their numerical algorithms and seeds;
  path handling and machine-readable exports were adapted to this layout.
- Augmented-model, paired-table and probability-scale reconstruction entry
  points are identified in `reconstruction_provenance.json`.
- Supplied paper image assets have identifying metadata removed. Their checksums
  are recorded separately under `paper_figures/`.

The repository contains one selected version of each publication file and no
symlinks. `CHECKSUMS.sha256` records this release. Original research folders were
left untouched during creation of the standalone repository.
