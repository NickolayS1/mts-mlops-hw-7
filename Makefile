PYTHON ?= python3

.PHONY: help setup run cross figures table verify test check clean-results

help:
	@echo "make setup          скачать движки и модели (~4.6 ГиБ)"
	@echo "make test           тесты агрегации"
	@echo "make run            полный замер всей сетки"
	@echo "make cross          перекрёстный замер конфигураций"
	@echo "make figures        построить графики из сырых данных"
	@echo "make table          пересобрать таблицу из сырых данных"
	@echo "make verify         проверить согласованность замеров"
	@echo "make check          убедиться, что отчёты воспроизводятся из данных"

setup:
	./scripts/download.sh

run:
	./scripts/run_all.sh

cross:
	$(PYTHON) -m bench.cross --rounds 11

figures:
	$(PYTHON) -m bench.figures

table:
	$(PYTHON) -m bench.env
	$(PYTHON) -m bench.table

verify:
	$(PYTHON) -m bench.verify

check:
	$(PYTHON) -m bench.table --out /tmp/table.check.md --csv /tmp/table.check.csv
	$(PYTHON) -m bench.facts > /tmp/facts.check.txt
	@diff -u results/table.md /tmp/table.check.md > /dev/null && echo "table.md воспроизводится"
	@diff -u results/table.csv /tmp/table.check.csv > /dev/null && echo "table.csv воспроизводится"
	@diff -u results/facts.txt /tmp/facts.check.txt > /dev/null && echo "facts.txt воспроизводится"

test:
	$(PYTHON) -m unittest discover -s tests -t . -v

clean-results:
	rm -f results/raw/*.json results/table.md results/table.csv
