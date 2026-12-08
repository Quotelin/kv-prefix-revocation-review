# Revocation and Authorized KV Prefix Sharing on Unified-Memory Desktops

Reviewer artifact for Chen-Cheng Lin's 16-page English revision 7 manuscript.

- [Paper PDF](paper.pdf)
- [DGX Spark experiment program and setup](reproduce/README.md)
- [Experiment results and table/figure index](results/README.md)

The package includes synthetic experiment inputs, the pinned engine image and
model identifiers, Spark analysis scripts, and selected archived Spark result
records in CSV and JSON. Both qualified and unqualified scale cells appear in
the coverage records. The PDF retains the manuscript's archived server appendix.
The downloadable results and launch commands cover DGX Spark.

## Check the archived results without a GPU

From the package root, use Python 3.11 or later with NumPy and Matplotlib:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy matplotlib
python reproduce/analysis/review.py --out review-output
```

This recomputes the main numerical tables and regenerates Figures 1–4 from
the archived inputs. It writes a verification report and artifacts to the named
directory. Figure appearance may vary by Matplotlib and font version.

## Rerun on DGX Spark

Follow [the setup instructions](reproduce/README.md), then run
`python reproduce/reproduce.py check` from the package root. Rerun one
campaign at a time. Fresh run directories are ignored by Git. Offline review
operates on the curated result archive under `results/`.

Code is Apache-2.0 under [LICENSE](LICENSE). Project-generated result data
and tables are CC BY 4.0 under [DATA-LICENSE.md](DATA-LICENSE.md).
