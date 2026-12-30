#!/bin/bash
set -eu
.venv/bin/python backbone/tables.py
cd backbone
pandoc REPORT.md --metadata title='浅水场重构实验' --metadata lang=zh-CN --css style.css --self-contained -o report.html
