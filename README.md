# Tái lập T2f và dự báo chuỗi thời gian

Đây là đồ án môn học của mình, dựa trên bài báo *T2f: Actor-critic reinforcement learning for time-series forecasting* của João Sousa và Roberto Henriques (2026).

T2f sử dụng nhiều mô hình dự báo cục bộ, sau đó dùng Actor–Critic (TD3) để học cách kết hợp kết quả của các mô hình. Mình tìm hiểu và chạy thử cách tiếp cận này trên dữ liệu nhiệt độ dầu máy biến áp (ETT) và phụ tải điện (ELD), rồi thử một số cách cải tiến và giải thích kết quả dự báo.

## Nội dung thực hiện

**Giữa kỳ**

- Đọc bài báo, tìm hiểu các mô hình cục bộ và cách TD3 học trọng số.
- Chạy thử mã T2f, xử lý một số lỗi khi chuẩn bị dữ liệu và chạy với thư viện mới.
- Thực nghiệm các cách dự báo `level`, `delta` và `delta_ridge` trên ETTh, ETTm và một chuỗi ELD.

**Cuối kỳ**

- Mở rộng thử nghiệm với các dự báo Last, Daily, Weekly, NLinear, DLinear và Ridge Calendar.
- So sánh cách lấy trung bình, Stacking và các cách học trọng số dự báo.
- Đánh giá bằng MAE, RMSE, sMAPE trên các khoảng dự báo khác nhau.
- Dùng Shapley Value để xem từng thành viên đóng góp thế nào vào kết quả Stacking; dùng PFI để kiểm tra mức độ phụ thuộc vào từng thành viên.
- Thử bỏ các thành viên có trọng số gần bằng 0 và so sánh lại sai số.

Phần cải tiến cuối kỳ có thay đổi mô hình thành viên và cách đánh giá nên không coi các chỉ số thu được là kết quả tái lập nguyên vẹn bảng số liệu trong bài báo gốc.

## Dữ liệu

| Bộ dữ liệu | Giá trị dự báo | Tần suất sử dụng trong thực nghiệm cuối kỳ |
| --- | --- | --- |
| ETTh | Nhiệt độ dầu máy biến áp (OT) | 1 giờ |
| ETTm | Nhiệt độ dầu máy biến áp (OT) | 15 phút |
| ELD | Phụ tải điện | Gộp theo khung 6 giờ |

Các kết quả ELD cuối kỳ trong repository được tính trên dữ liệu đã gộp 6 giờ, không phải dự báo trực tiếp ở độ phân giải 15 phút.

## Xem kết quả và chạy demo

Cài các thư viện cần thiết:

```bash
python -m pip install -r requirements.txt
```

Mở notebook:

```bash
jupyter notebook notebooks/final_experiments.ipynb
```

Notebook này đọc **dự báo đã lưu** trong `results/final/` để tính lại các bảng sai số, Shapley, PFI và kết quả rút gọn Stacking. Có thể chạy lần lượt từng cell để xem cách tính và biểu đồ. Notebook **không huấn luyện lại toàn bộ mô hình**.

## Các file chính

| Đường dẫn | Nội dung |
| --- | --- |
| `src/data.py` | Đọc và xử lý dữ liệu cho thực nghiệm giữa kỳ |
| `src/model.py` | Tích hợp T2f và phần điều chỉnh VAR |
| `src/experiment.py` | Thiết lập và chạy các lượt thực nghiệm |
| `src/evaluation.py` | Tính chỉ số đánh giá, Shapley, PFI và rút gọn Stacking từ dự báo đã lưu |
| `run_experiment.py` | Chạy lại thực nghiệm giữa kỳ khi có đủ mã và dữ liệu đầu vào |
| `notebooks/forecasting.ipynb` | Notebook thực nghiệm giữa kỳ |
| `notebooks/final_experiments.ipynb` | Notebook xem kết quả cuối kỳ |
| `results/reference/` | Kết quả thực nghiệm giữa kỳ |
| `results/final/` | Dự báo, trọng số và các bảng kết quả cuối kỳ |

**Lưu ý:** Bản clone GitHub không chứa toàn bộ dữ liệu gốc và thư mục mã T2f trong `upstream/`. Vì vậy, lệnh huấn luyện lại bằng `run_experiment.py` cần khôi phục các đầu vào đó trước; xem `MIDTERM.md` để biết cách chuẩn bị. Những file dự báo đã lưu trong `results/final/` vẫn có thể dùng để chạy notebook demo.

## Tài liệu tham khảo

- [Bài báo T2f](https://doi.org/10.1007/s00521-026-12209-6)
- [Mã nguồn của tác giả](https://github.com/jfpsousa/t2f)
- [Dữ liệu và mã phát hành trên Zenodo](https://zenodo.org/records/20718388)
