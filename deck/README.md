# Defense deck

- `DR_defense_deck.pptx` — editable 45-slide 16:9 PowerPoint, with speaker notes on every slide.
- `DR_defense_deck.pdf` — matching PDF export.
- `build_deck.py` — reproducible PowerPoint builder (requires python-pptx + Pillow).
- `PRESENTER_NOTES.md` — recommended 15-minute path, data-issue answers, likely jury questions and demo sequence.

The deck is intentionally long for a full project defense and includes supporting/backup slides; focus the oral talk on the main findings.

## Dune-inspired alternate

- `DR_defense_dune.pptx` — alternate 45-slide version with a desert-night / spice-ochre / parchment palette, inspired by the cinematic desert aesthetic of *Dune*.
- `DR_defense_dune.pdf` — PDF export.
- `build_dune_deck.py` — reproducible builder. This is an original visual treatment using project content and properly credited public images; it does not use Dune film artwork, logos, fonts or proprietary assets.

Build with `python3 deck/build_dune_deck.py`, then export with LibreOffice:
`soffice --headless --convert-to pdf --outdir deck deck/DR_defense_dune.pptx`.
