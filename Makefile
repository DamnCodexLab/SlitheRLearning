# What: pack the FPGA design, the report and the slides as the course wants them.
# Why: the design is spread over fpga/ and has no Vivado project of its own.
# Goal: submit/team12_final_v2.zip, ready for NTU COOL.
#
#   make project EXPORT=<directory written by fpga/cv_process/export.py>
#                   a new submit/NEXYS_A7, needs Vivado 2024.2; only after a change to the design
#   make archive    the zip, needs submit/NEXYS_A7, LaTeX and zip
TEAM ?= 12
VERSION ?= 2
VIVADO ?= vivado

PACKAGE_NAME := team$(TEAM)_final
REPORT_SOURCE := report/paper/main.pdf
REPORT_NAME := $(PACKAGE_NAME)_report.pdf
SLIDES_SOURCE := report/slides/slides_draft.pdf
SLIDES_NAME := $(PACKAGE_NAME)_slides.pdf
DIST_DIR ?= submit
PROJECT_DIR ?= $(DIST_DIR)/NEXYS_A7
PACKAGE_DIR := $(DIST_DIR)/$(PACKAGE_NAME)
ARCHIVE := $(PACKAGE_NAME)_v$(VERSION).zip

all:
	cd report/paper && latexmk -xelatex -shell-escape -halt-on-error main.tex

project:
	$(VIVADO) -mode batch -nolog -nojournal -source fpga/cv_process/project.tcl -tclargs "$(EXPORT)" "$(PROJECT_DIR)"

archive: all
	test -f "$(PROJECT_DIR)/NEXYS_A7.xpr"
	rm -rf "$(PACKAGE_DIR)" "$(DIST_DIR)/$(ARCHIVE)"
	mkdir -p "$(PACKAGE_DIR)"
	cp "$(REPORT_SOURCE)" "$(PACKAGE_DIR)/$(REPORT_NAME)"
	cp "$(SLIDES_SOURCE)" "$(PACKAGE_DIR)/$(SLIDES_NAME)"
	cp -R "$(PROJECT_DIR)" "$(PACKAGE_DIR)/NEXYS_A7"
	cd "$(DIST_DIR)" && zip -qr "$(ARCHIVE)" "$(PACKAGE_NAME)"
	rm -rf "$(PACKAGE_DIR)"

clean:
	cd report/paper && latexmk -c main.tex
	rm -rf "$(PACKAGE_DIR)" "$(DIST_DIR)/$(ARCHIVE)"

.PHONY: all project archive clean
