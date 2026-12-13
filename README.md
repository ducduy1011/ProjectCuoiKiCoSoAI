# Phần mở rộng — Pacman tìm đường và né ba ma

Bài tập lớn Cơ sở trí tuệ nhân tạo, gồm Berkeley CS188 Spring 2026
Project 1, 2, 3, 5 và phần mở rộng Pacman tìm đường, né ba ma trên mê cung 61×61.

## Các nhánh

| Nhánh | Nội dung |
|---|---|
| `main` | Bản tổng hợp, chứa đủ mã nguồn và dữ liệu để chạy phần mở rộng |
| `project-1` | Tìm kiếm DFS, BFS, UCS, A* và heuristic |
| `project-2` | Reflex, Minimax, Alpha-Beta, Expectimax và hàm đánh giá |
| `project-3` | Value Iteration, Prioritized Sweeping, Q-learning và Q xấp xỉ |
| `project-5` | Perceptron, hồi quy, phân loại, RNN, CNN, attention và GPT tự chọn |
| `phan-mo-rong` | Kịch bản 61×61 với ba ma, tích hợp kỹ thuật của bốn project |

## Các tệp lời giải

| Project | Thư mục | Tệp triển khai theo đề |
|---|---|---|
| 1 | `project1/search` | `search.py`, `searchAgents.py` |
| 2 | `project 2` | `multiAgents.py` |
| 3 | `project 3` | `valueIterationAgents.py`, `qlearningAgents.py`, `analysis.py` |
| 5 | `project 5` | `models.py`, `losses.py`, `train.py` |

`project 5/gpt_model.py` là lời giải Q7 tự chọn, kèm `chargpt.py` và `input.txt` để chạy.
Các tệp bộ khung, layout, test và dữ liệu được giữ kèm để người chấm thực thi.
Không làm các câu AI Usage Reflection and Collaborators theo phạm vi bài nộp.

## Cài đặt và chạy

Dùng Python 3.12. Khuyến nghị tạo môi trường riêng ở thư mục repository:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Kích hoạt môi trường trước khi dùng các lệnh `python` bên dưới.
Máy cần Tkinter nếu mở cửa sổ trò chơi. Không cần GPU.
`requirements.txt` ghi các phiên bản đã dùng, không đóng gói môi trường `.venv`.

Chạy autograder trong đúng thư mục project, không trộn các tệp `util.py`, `game.py`
hoặc `pacman.py` của các project:

```powershell
cd project1/search
python autograder.py --no-graphics
```

Tương tự, chuyển tới `project 2`, `project 3`, `project 5` rồi chạy cùng lệnh.
Kiểm tra một câu bằng `python autograder.py -q q4 --no-graphics`.
Project 5 sẽ huấn luyện lại, không đòi hỏi trọng số có sẵn để chấm điểm.

Từ gốc repository, chạy phần mở rộng:

```powershell
python -B mo_rong/ba_ma_61/test_scenario.py
python -B mo_rong/ba_ma_61/verify.py --folder mo_rong/ket_qua_ba_ma_61/20261213_133841
python -B mo_rong/ba_ma_61/present.py demo --folder mo_rong/ket_qua_ba_ma_61/20261213_133841
```

Đổi `demo` thành `astar` để xem lời giải A* tĩnh, `viewer` để xem bảng số liệu,
hoặc `figures` để xuất lại hình từ CSV/NPZ. GUI phát lại quỹ đạo thực đã lưu,
không tính lại quyết định của agent trong lúc phát.

Huấn luyện và thực nghiệm lại toàn bộ:

```powershell
python -B mo_rong/ba_ma_61/experiment.py all
```

Lệnh `all` tốn thời gian, tạo thư mục kết quả mới và cập nhật `current_run.txt`.
Để giữ nguyên bản kết quả nộp, có thể chạy trên bản sao repository.
Đọc thêm `mo_rong/ba_ma_61/README.txt` và `protocol.json`.

## Phạm vi và kết quả lưu kèm

Kết quả autograder cục bộ đã lưu: P1 26/25, P2 25/25, P3 26/25, P5 25/25.
P1 có điểm thưởng Q7, P3 có điểm thưởng Q4. Đây không phải điểm Gradescope.
Nhật ký ở `nhat_ky_kiem_chung/`, không phải kết quả của một lần chấm mới khi đóng gói.

Phần mở rộng chỉ có một bản đồ 61×61 với ba ma cách nhau, không dùng các kịch bản
41×41, 81×81 hoặc hai ma trước đây. Bộ kết quả có 700 episode đánh giá,
24.000 episode huấn luyện và dữ liệu tìm kiếm, bộ nhớ, nhận dạng địa hình.
Expectimax đạt 42/50, ApproxQ đạt 135/150 trên địa hình thật,
TabularQ đạt 0/150. Phân loại địa hình đạt 889/900 ảnh kiểm tra.
Các thất bại và giới hạn vẫn được giữ trong CSV và thuyết minh.

Trọng số, bảng Q, ma trận, seed, cấu hình, quỹ đạo, CSV và nhật ký nằm trong
`mo_rong/ket_qua_ba_ma_61/20261213_133841`. Tám ảnh minh chứng nằm ở `anh_chup/`.
`mo_rong/run.py` được giữ vì phần tìm kiếm tĩnh dùng một số lớp/hàm trong tệp này,
các cấu hình lịch sử trong thư viện đó không phải kịch bản thực nghiệm hiện tại.

Wrapper `bao_cao/cong_cu/chay_gridworld.py` sửa tương thích giao diện chữ của bộ
khung P3 ở Python hiện tại mà không sửa tệp Berkeley:

```powershell
python bao_cao/cong_cu/chay_gridworld.py -a value -i 5 -t
```

## Nguồn bộ khung

- [Project 1](https://inst.eecs.berkeley.edu/~cs188/sp26/projects/proj1/)
- [Project 2](https://inst.eecs.berkeley.edu/~cs188/sp26/projects/proj2/)
- [Project 3](https://inst.eecs.berkeley.edu/~cs188/sp26/projects/proj3/)
- [Project 5](https://inst.eecs.berkeley.edu/~cs188/sp26/projects/proj5/)

Giữ nguyên thông báo bản quyền và nguồn gốc trong từng tệp Berkeley/minGPT.
Repository phục vụ nộp và chấm bài, nên giữ ở chế độ riêng tư.
