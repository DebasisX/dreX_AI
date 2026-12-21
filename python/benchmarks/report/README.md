# python/benchmarks/report: LaTeX report and PDF

`latex.py` renders `results.json` into `report.tex`: machine, model and method; summary of the best dreX
configuration against each competitor family; per batch size a table and pgfplots bar charts; strategy
appendix. `compile.py` compiles it with `tectonic`, `pdflatex`, `xelatex` or `lualatex` from `PATH`, else a
cached or downloaded tectonic, and removes the auxiliary files. Re-render with
`python -m python.benchmarks render <results.json>`.
