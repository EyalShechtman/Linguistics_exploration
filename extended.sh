#!/bin/sh
set -eu
cd "$(dirname "$0")"
python fetch.py
python wordstudy.py
python extend.py
python fresh.py
python teach.py
python endings.py
python markers.py
python prepositions.py
python confirmation.py
python -m unittest -q
python report.py research.html
python compile_guide.py research.html original-guide.html
python assemble.py original-guide.html guide.html
