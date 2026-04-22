PYTHON ?= python3

.PHONY: install run clean

install:
	$(PYTHON) -m pip install -r requirements.txt

run:
	$(PYTHON) src/process_digits_gpu.py --output-dir proof --batch-size 256 --max-images 1797

clean:
	rm -f proof/sample_before_after.png proof/run_log.txt
