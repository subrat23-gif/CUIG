CONTINUAL UNLEARNING PRESENTATION (LaTeX Beamer)

Files:
- continual_unlearning_presentation.tex
- cuig_slide_assets/: selected figures cropped from the supplied CUIG paper

Compile from this directory with:
  pdflatex continual_unlearning_presentation.tex
  pdflatex continual_unlearning_presentation.tex

The second pass updates Beamer's total-page counter.

The deck has 12 slides and uses standard Beamer, TikZ, booktabs, graphicx,
amsmath, xcolor and lmodern packages.

Notes on data integrity:
- Task 1 threshold medians are calculated from the 84 validated concept/top-k rows.
- Style top-k=0.20 was absent and is shown as unavailable.
- Task 1 RA-I/RA-C values are not shown because the supplied evaluation export
  did not yield reliably identified RA-I/RA-C fields.
- Task 1 drift values show the terminal available cumulative records.
- Task 2 values are transcribed from the uploaded Task 2 report, Section 5.1.
