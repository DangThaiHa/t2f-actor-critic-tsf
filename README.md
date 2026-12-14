# T2F — tái lập thực nghiệm và đánh giá cuối kỳ

Repository lưu mã thực nghiệm giữa kỳ (`src/`, `run_experiment.py`), hai notebook
hiện có và kết quả dự báo cuối kỳ trong `results/final/`. Các file gốc
trên GitHub được giữ nguyên; code phân tích XAI được bổ sung trong
`src/evaluation.py` và notebook `notebooks/final_experiments.ipynb`.

## Demo cuối kỳ trên GitHub

```bash
python -m pip install -r requirements.txt
jupyter notebook notebooks/final_experiments.ipynb
```

Mở notebook từ thư mục repository và chạy các cell theo thứ tự. Notebook đọc
các dự báo test trong `results/final/full/*/forecasts.npz`, tính lại MAE,
RMSE, sMAPE, Shapley, PFI và kết quả rút gọn Stacking. Phần giải thích XAI
được đặt trong **file cũ** `src/evaluation.py`. Không cần tải lại CSV gốc
để chạy phần demo mặc định.

Các phương pháp mở rộng cuối kỳ gồm Last, Daily, Weekly, NLinear, DLinear,
Ridge Calendar và các cách kết hợp Stacking, Actor-MAE, TD3. Các tệp
`selection.json` ghi phương án đã chọn bằng validation; notebook **không học
lại trọng số trên test**.

**Giới hạn cần nói rõ khi demo:**

- Kết quả trên GitHub là dự báo từ lần chạy trước, không phải mô hình được
  huấn luyện lại khi chạy notebook.
- Thí nghiệm **Stacking chỉ dùng 512 mốc** ở slide 10 chưa có dự báo thành
  viên/tệp dữ liệu gốc tương ứng trên GitHub, nên không đưa phép thử này vào
  notebook. Khi thuyết trình cần nói rõ chưa tái chạy được.
- Dữ liệu ELD trong kết quả cuối kỳ được gộp thành bước 6 giờ; kết quả
  không chứng minh tái lập hoàn toàn bài báo T2F.
- PFI dịch vòng các cửa sổ dự báo của từng thành viên trong cùng trạm,
  30 lượt với seed 42. Shapley tính theo mốc tham chiếu là giá trị Last.
  Việc giảm số nhánh trong Stacking chưa được đo về thời gian suy luận.

## Huấn luyện lại mã giữa kỳ

`run_experiment.py` vẫn giữ nhiệm vụ cũ, nhưng cần chuẩn bị các tệp Parquet
ETTh/ETTm/ELD dưới `data/` và mã gốc `upstream/t2f_base.py` từ bộ ZIP bàn
giao. Những file này không được đưa lên GitHub vì dung lượng/nguồn dữ liệu.

```bash
python run_experiment.py --datasets ETTh ETTm --profile main
```

Nếu thiếu mã hoặc dữ liệu, script báo tên file cần bổ sung thay vì dừng vì
`ModuleNotFoundError`. Để chạy lại toàn bộ hệ thống mở rộng cuối kỳ từ đầu,
cần bộ code và dữ liệu trong ZIP cuối kỳ; repository hiện tại chỉ chứa các
mã cũ và kết quả thực nghiệm đã lưu. Phần demo không phụ thuộc `final/`.

## Kết quả đã lưu

- `results/final/comparison.csv`: điểm test theo từng phương pháp và giao thức.
- `results/final/coverage.csv`: phạm vi dữ liệu, số mốc train và test.
- `results/final/paired_midterm.csv`: so sánh trên đúng các gốc dự báo giữa kỳ.
- `results/final/paired_blocks.csv`: khoảng bootstrap cho chênh lệch MAE.
- `results/final/full/ETTm_h30/` và `ETTm_h96/`: dự báo từng thành viên,
  tổ hợp Stacking và trọng số `selection.json`.

Những phần trăm/độ đo trong slide được báo cáo với đơn vị và bước dự báo cụ thể;
không so trực tiếp với số của bài báo gốc vì tiền xử lý và kiến trúc mở rộng khác nhau.
