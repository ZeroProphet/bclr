PDFLATEX ?= /Library/TeX/texbin/pdflatex

.PHONY: all clean

all: main.pdf

main.pdf: main.tex
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error main.tex
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error main.tex

clean:
	rm -f main.aux main.log main.out main.toc
