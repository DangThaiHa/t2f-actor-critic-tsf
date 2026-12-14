# Hướng dẫn code cuối kỳ theo slide T2F

Đây là phiên bản bổ sung so với nhánh `main` ban đầu. Các file `src/` và
`results/final/` hiện có được giữ nguyên, không sửa nội dung dự báo đã lưu.

## Chạy ngay trên GitHub clone

```bash
python -m pip install -r requirements-demo.txt
python -m final.xai
python -m final.summarize
jupyter notebook notebooks/demo_student_version.ipynb
```

Notebook có thể chạy **không cần CSV gốc** và hiển thị các kết quả cuối kỳ
trong slide. Khi không có CSV, cell so sánh 512 mốc sẽ chỉ đọc
`results/slide_demo/history.csv` đã lưu từ lần chạy trước và báo rõ không
huấn luyện lại. Các phần XAI tính lại từ `results/final/full/ETTm_h30` và
`ETTm_h96` đã lưu, không dùng số liệu nhập sẵn từ slide.

Muốn huấn luyện lại với 512 mốc:

```bash
# Cần data/final/ETTm1.csv và ETTm2.csv của ZIP dự án đầy đủ.
python -m final.history_demo
```

Muốn chạy lại toàn bộ ETTh/ETTm/ELD cần thêm các CSV/Parquet gốc, nên không
thể chạy chỉ từ source clone của GitHub. Dữ liệu gốc nằm trong bộ ZIP bàn giao,
không được upload lên GitHub để tránh tăng dung lượng repository. Xem `DEMO.md`.

## Khác nhau giữa các nhánh thực nghiệm

- `src/`: thực nghiệm giữa kỳ.
- `upstream/`: mã tác giả có sửa lỗi tương thích thư viện.
- `reproduction/`: thử tái thực nghiệm T2F tác giả theo giao thức giới hạn.
- `final/`: sáu thành viên Last/Daily/Weekly/NLinear/DLinear/Ridge Calendar,
  Stacking, Actor-MAE, TD3 và giải thích Shapley/PFI.
- `results/final/`: dự báo gốc đã lưu, không được tính là huấn luyện mới.

**Lưu ý:** Đối chiếu với slide sử dụng ELD gộp 6 giờ, không phải ELD 15 phút;
PFI đo thay đổi MAE theo dịch vòng, Shapley có mốc tham chiếu là Last.
Điểm khớp với slide không có nghĩa là tái hiện hoàn toàn benchmark bài báo.
