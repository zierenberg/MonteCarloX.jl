MAIN = montecarlox_overview_15min

all: $(MAIN).pdf

$(MAIN).pdf: $(MAIN).tex
	latexmk -pdf $(MAIN).tex

clean:
	latexmk -c
