MỞ RỘNG HIỆN TẠI: MỘT BẢN ĐỒ 61x61, BA MA
Không dùng 41x41/81x81 trong thí nghiệm hiện tại. Seed ma trận 113,
S=(59,59), G=(1,1), ba ma ở bước BFS 28/70/112: (59,39), (51,9), (21,1).
Quy tắc chung 20%/50%/80% chiều dài đường BFS; ma cách nhau ít nhất 42 bước
trong nhiệm vụ cố định. Giá 1/5/10; Stop giá 1.
Lượt P→ma1→ma2→ma3, chạm ma dừng ngay, ma chọn đều hướng hợp lệ.
Mã và số liệu cũ là lịch sử, không được gán thành kết quả ba ma.

CHẠY TỪ THƯ MỤC CUOIKI
powershell -ExecutionPolicy Bypass -File .\mo_rong\chay_ba_ma_61.ps1
Thêm astar để xem A* tĩnh; viewer xem CSV; check chạy mười kiểm thử;
verify kiểm chứng kết quả; all chạy lại toàn bộ và tạo thư mục mới.
Cần Python 3.12, PyTorch CPU, NumPy, Matplotlib, Tkinter; không cần GPU.
GUI là phát lại quỹ đạo tính thật, không phải tính agent lại trong lúc phát.

GIAO THỨC
P2: bốn điều khiển, 50 seed 1001..1050, depth=2, ba ma.
P3: TabularQ/ApproxQ, ba seed học 17/29/43, 4000 episode/loại/seed.
Train trên chính bản đồ đã biết; cùng world instance khi test TabularQ.
Đầu 1000 episode start cách G 12..30 BFS, sau đó start ngẫu nhiên >=12;
mỗi episode thứ ba trong pha sau dùng S của nhiệm vụ. Epsilon .25→.1;
alpha bảng .3, xấp xỉ .03, gamma .9. Test epsilon=alpha=0.
Tổng 700 episode test; P1 100 timing/30 memory; P5 1800/450/900 ảnh.
Tất cả ma trận khác và kết luận chuyển sang bản đồ mới đều bỏ khỏi phần mở rộng.
Đỏ→xám là A* expanded tĩnh tham chiếu, không phải giá địa hình/cây Expectimax.
SCORE game khác PATH COST. Seed 1001 là ván minh họa định trước, không chọn theo thắng.

KẾT QUẢ
P2: P1_fixed_route 14/50, Minimax 38/50, AlphaBeta 38/50, Expectimax 42/50
ApproxQ 135/150, bảng 0/150, BFS guidance 0/50. Giữ rõ thất bại/hạn chế.
P5 889/900, map 1852/1900; A* giá thật/dự đoán/10% lỗi có cost 350/350/376.
Chi tiết trong phan_mo_rong.tex, CSV, metadata/protocol, verification.json.
