# Final report — version 3

[Read the final report](pdf/final-report-v3.pdf). The report includes the completed six-arm LeWorldModel-style predictor + CEM closed-loop evaluation.

- `pdf/`: submitted-format report, four main pages plus references and appendices.
- `latex/`: editable ACM LaTeX source and bibliography.
- `latex/figures/`: vector PDF/SVG figures, Matplotlib source, and small plotting-data excerpt.

Build with a TeX distribution that includes `acmart` and `latexmk`:

```bash
cd report/v3/latex
latexmk -pdf main.tex
```

The checked-in PDF is the final experimental report. Rebuilding requires no training data or checkpoints.
