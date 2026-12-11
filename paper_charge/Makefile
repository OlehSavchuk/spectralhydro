MAIN = main
FIGS = figures/prl_charge_susc_and_two_wave.pdf \
       figures/prl_electric_charge_d_measure.pdf \
       figures/prl_charge_diffusivity_and_cms.pdf \
       figures/supp_charge_pratt_vs_kapusta.pdf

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
	zip -r spectralhydro_charge_prl_overleaf.zip $(MAIN).tex supplemental.tex references.bib figures/*

clean:
	rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).blg $(MAIN).log $(MAIN).out $(MAIN).Notes.bib $(MAIN).synctex.gz
