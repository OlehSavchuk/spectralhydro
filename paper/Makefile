MAIN = main
FIGS = figures/prl_sources_eos.pdf \
       figures/prl_g2_deta_3panel.pdf \
       figures/prl_g2_dphi_and_widths.pdf \
       figures/prl_pt_and_harmonics.pdf \
       figures/appendix_kapusta_vs_pratt.pdf \
       figures/appendix_algorithm_verification.pdf

all: $(MAIN).pdf supplemental.pdf

$(MAIN).pdf supplemental.pdf: $(MAIN).tex supplemental.tex references.bib $(FIGS)
	@if command -v pdflatex >/dev/null 2>&1; then \
		pdflatex -interaction=nonstopmode $(MAIN).tex && \
		bibtex $(MAIN) && \
		pdflatex -interaction=nonstopmode $(MAIN).tex && \
		pdflatex -interaction=nonstopmode $(MAIN).tex && \
		pdflatex -interaction=nonstopmode supplemental.tex && \
		bibtex supplemental && \
		pdflatex -interaction=nonstopmode supplemental.tex && \
		pdflatex -interaction=nonstopmode supplemental.tex; \
	else \
		MPLCONFIGDIR=/tmp/mpl ../.venv/bin/python build_pdf.py; \
	fi

overleaf-zip:
	zip -r spectralhydro_overleaf.zip $(MAIN).tex supplemental.tex references.bib figures/*

clean:
	rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).blg $(MAIN).log $(MAIN).out $(MAIN).Notes.bib $(MAIN).synctex.gz
