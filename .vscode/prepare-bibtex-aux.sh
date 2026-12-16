#!/bin/sh
set -eu

out_dir=$1
job=$2
source_file=$3

# Even in draft mode pdfLaTeX can remove a previous SyncTeX file.
# Isolate this pass so that the BibTeX recipe never changes the PDF or SyncTeX.
scratch=$(mktemp -d "$out_dir/.bibtex-aux.XXXXXX")
trap 'rm -r -- "$scratch"' EXIT
trap 'exit 1' HUP INT TERM

pdflatex -draftmode -synctex=0 -interaction=nonstopmode -file-line-error \
    "-output-directory=$scratch" "$source_file"
cp -- "$scratch/$job.aux" "$out_dir/$job.aux"
