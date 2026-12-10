MAIN = main
FIGS = figures/bjorken_pt_rapidity_correlator.png \
       figures/inhomogeneous_3d_fireball_pt_covariance.png \
       figures/speedup_and_conservation.pdf \
       figures/star_200gev_pt_comparison.pdf \
       figures/eos_and_hydro_responses.pdf \
       figures/lhc_g2_savchuk_kapusta_continuation.pdf \
       figures/soft_ridge_deta_dphi.pdf \
       figures/appendix_kapusta_vs_pratt.pdf

all: $(MAIN).pdf

$(MAIN).pdf: $(MAIN).tex references.bib $(FIGS)
	@if command -v pdflatex >/dev/null 2>&1; then \
		pdflatex -interaction=nonstopmode $(MAIN).tex && \
		bibtex $(MAIN) && \
		pdflatex -interaction=nonstopmode $(MAIN).tex && \
		pdflatex -interaction=nonstopmode $(MAIN).tex; \
	else \
		MPLCONFIGDIR=/tmp/mpl ../.venv/bin/python build_pdf.py; \
	fi

overleaf-zip:
	zip -r spectralhydro_overleaf.zip $(MAIN).tex references.bib figures/*

clean:
	rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).blg $(MAIN).log $(MAIN).out $(MAIN).Notes.bib $(MAIN).synctex.gz
