# Assembling the CS 5330 report

`main.tex` is a blank IEEE conference template. Each author writes their own text and captions.

1. Replace the title and confirm author order. Fill the shared sections once. For each extension, paste the author's methods and results beneath the matching headings or save the fragments beside `main.tex` and uncomment their `\input` lines. Fragments should omit the document preamble and subsection heading.
2. Read, discuss and cite at least three relevant peer-reviewed papers. Use `\cite{abc}` or another matching key and uncomment both bibliography lines. Add any other sources to `references.bib`. The starter entries link to [the ABC database paper](https://academic.oup.com/rasti/article/2/1/45/6998590), [SimGAN](https://openaccess.thecvf.com/content_cvpr_2017/papers/Shrivastava_Learning_From_Simulated_CVPR_2017_paper.pdf) and [SimCLR](https://proceedings.mlr.press/v119/chen20j.html).
3. To include the transfer plot, uncomment the figure block, replace its caption and refer to it with `Fig.~\ref{fig:transfer}`. For a two-column plot use `figure*` in both environment tags.
4. From this directory, run `latexmk -pdf -halt-on-error -outdir=../results/report main.tex` with IEEEtran and BibTeX installed. Inspect `../results/report/main.pdf` for missing citations, unreadable labels and empty sections. Keep the abstract at most 200 words and the entire report at most eight pages, including figures and references.

## Before submitting to Gradescope

- Build the final PDF from the team-authored text. Check the title, names, abstract length, references, axis labels, captions and page count.
- Use the original December check-in description in the team README. Add the four names, dataset and demo links and commands for all four extensions. The [Extension 3 guide](../sim2real/README.md) describes only Graeme's implementation.
- Upload the report, source and README. Leave datasets, video, virtual environments, caches and the old project archive out. Add all four group members to the submission.
