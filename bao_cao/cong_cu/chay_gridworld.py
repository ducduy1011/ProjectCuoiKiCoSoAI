"""Chạy Gridworld, sửa tương thích hiển thị chữ mà không đổi mã Berkeley.

Ví dụ từ CuoiKi:
    python bao_cao/cong_cu/chay_gridworld.py -a value -i 5 -t
Không cần nộp script này cho autograder.
"""

from itertools import zip_longest
from pathlib import Path
import os
import runpy
import sys


def main():
    project = Path(__file__).resolve().parents[2] / "project 3"
    sys.path.insert(0, str(project))
    os.chdir(project)

    import textGridworldDisplay

    def transpose_columns(*columns):
        # Hai lời gọi list(*columns) trong indent() của bản khung bị lỗi.
        # Chỉ thay tên list trong module hiển thị; không đổi builtins.list.
        # zip_longest giữ đủ dòng khi các ô có chiều cao khác nhau.
        return list(zip_longest(*columns, fillvalue=""))

    textGridworldDisplay.list = transpose_columns
    sys.argv[0] = str(project / "gridworld.py")
    runpy.run_path(str(project / "gridworld.py"), run_name="__main__")


if __name__ == "__main__":
    main()
