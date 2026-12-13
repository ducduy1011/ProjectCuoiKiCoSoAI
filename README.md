# Project 5 — ProjectCuoiKiCoSoAI

Nhánh này chứa bộ mã chạy độc lập của Project 5 Berkeley CS188 Spring 2026.

Tệp lời giải cần nộp: `models.py`, `losses.py`, `train.py`, nằm trong `project 5`.
Giữ kèm bộ khung, autograder, layout/test và dữ liệu có liên quan để chạy kiểm tra.

Q7 tự chọn có trong `gpt_model.py`, chạy bằng `python chargpt.py`.

## Chạy

Dùng Python 3.12, cài thư viện bằng `python -m pip install -r requirements.txt`.
Sau đó chạy từ thư mục `project 5`:

```powershell
python autograder.py --no-graphics
```

Chấm một câu: `python autograder.py -q q4 --no-graphics`.
GUI yêu cầu Tkinter. Không làm AI Usage Reflection and Collaborators.
Nhật ký kiểm chứng trước khi đóng gói nằm ở `nhat_ky_kiem_chung/`.
Tệp mã nguồn được sao chép nguyên byte từ bản đã làm, xem `MANIFEST_SHA256.json`.

Bản tổng hợp có ở nhánh `main`, kịch bản 61×61 ba ma ở nhánh `phan-mo-rong`.
Nhánh mở rộng giữ đủ cả bốn bộ khung vì trực tiếp import lời giải của bốn project.

Nguồn đề và bộ khung: https://inst.eecs.berkeley.edu/~cs188/sp26/projects/proj5/
Giữ nguyên thông báo bản quyền Berkeley và các nguồn được dẫn trong tệp.
