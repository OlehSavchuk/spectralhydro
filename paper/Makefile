MAIN = main
FIGS = figures/bjorken_pt_rapidity_correlator.png \
       figures/inhomogeneous_3d_fireball_pt_covariance.png \
       figures/speedup_and_conservation.pdf \
       figures/star_200gev_pt_comparison.pdf \
       figures/eos_and_hydro_responses.pdf \
       figures/soft_ridge_deta_dphi.pdf

all: $(MAIN).pdf

$(MAIN).pdf: $(MAIN).tex references.bib $(FIGS)
	pdflatex -interaction=nonstopmode $(MAIN).tex
	bibtex $(MAIN)
	pdflatex -interaction=nonstopmode $(MAIN).tex
	pdflatex -interaction=nonstopmode $(MAIN).tex

overleaf-zip:
	zip -r spectralhydro_overleaf.zip $(MAIN).tex references.bib figures/*

clean:
	rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).blg $(MAIN).log $(MAIN).out $(MAIN).Notes.bib $(MAIN).synctex.gz
