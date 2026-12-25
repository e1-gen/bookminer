# Demo set (examples/demo/)

Do not put documentation files inside `examples/demo/`: every supported file in
that folder is treated as part of the input document.

Every file in this folder is synthetic text written for BookMiner and released
under **CC0-1.0** (public domain dedication). No scanned book pages, no
third-party text, no non-public collections.

To the extent possible under law, the BookMiner contributors have waived all
copyright and related or neighboring rights to this demo set. See
<https://creativecommons.org/publicdomain/zero/1.0/>.

| File | Format | What it exercises |
|---|---|---|
| `01_chapter_scan.png` | image | OCR path (use a vision engine or `--engine mock`) |
| `02_typeset_chapter.pdf` | PDF with text layer | text extraction without OCR |
| `03_chapter.epub` | EPUB | spine/chapter parsing |
| `04_notes.docx` | DOCX | headings, lists, tables |
| `05_colophon.txt` | TXT | plain text |

Regenerate the set with:

```bash
python examples/make_demo.py
```

Run BookMiner on it from the repository root:

```bash
bookminer run demo --engine mock --input examples/demo
```
