LATEX ?= tectonic

.PHONY: all article clean

all: article

article:
	mkdir -p build
	$(LATEX) -o build article.tex

clean:
	rm -rf build dist .ci-fontcheck
	rm -f *.aux *.log *.out *.toc *.bbl *.blg *.bcf *.run.xml *.synctex.gz *.fls *.fdb_latexmk *.xdv
	rm -f article.pdf
