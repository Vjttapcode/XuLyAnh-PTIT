#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Script kiểm tra và load mô hình StarDist
"""

import sys
import os
import io

# Fix encoding for Windows console
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

from stardist.models import StarDist2D

print("Kiểm tra mô hình StarDist...")

# Kiểm tra các mô hình có sẵn
print("\nCác mô hình có sẵn:")
try:
    StarDist2D.from_pretrained()
except Exception as e:
    print(f"Lỗi: {e}")

# Thử load từng mô hình
models_to_try = ['2D_versatile_fluo', '2D_versatile_he', '2D_paper_dsb2018']

for model_name in models_to_try:
    print(f"\nThử load mô hình: {model_name}")
    try:
        model = StarDist2D.from_pretrained(model_name)
        print(f"✅ Thành công! Mô hình {model_name} đã sẵn sàng")
        break
    except Exception as e:
        print(f"❌ Lỗi: {e}")

