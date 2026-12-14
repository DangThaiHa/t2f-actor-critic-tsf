# Demo theo slide cuối kỳ

Cài `python -m pip install -r requirements-demo.txt`, mở `notebooks/demo_student_version.ipynb` bằng VS Code hoặc Jupyter, Run All. Notebook đã được chạy kiểm tra.

- Slide 3–8: tính lại chỉ số và bootstrap từ forecast đã lưu; so sánh giữa kỳ dùng kết quả đã đối chiếu cùng origin.
- Slide 10: `python -m final.history_demo` huấn luyện lại các expert 512 mốc và SLSQP trên meta; full dùng forecast đã lưu.
- Slide 11–14: `python -m final.xai` tính Shapley, PFI (30 lượt, seed 42 khởi tạo riêng mỗi thành viên), rút gọn theo trọng số <= 1e-12.
- PFI trung bình khớp slide; SD mẫu tính với ddof=1.
- ELD 6 giờ, không phải 15 phút. Không huấn luyện lại toàn bộ mô hình trong demo. Các module huấn luyện cũ vẫn giữ nguyên. Không khẳng định tăng tốc suy luận hoặc tái lập hoàn toàn bài báo.
- Sai khác làm tròn: mức giảm bridge ETTm từ số đầy đủ là 22.46%, slide 22.47% do làm tròn trung gian.

**Khi chạy từ GitHub clone:** không có `data/final/ETTm1.csv` và
`ETTm2.csv`. Notebook dùng `results/slide_demo/history.csv` để **phát lại kết quả**
512 mốc đã chạy trước đây, không huấn luyện lại. Để thực sự huấn luyện lại,
chạy từ bộ ZIP dữ liệu đầy đủ. Thử nghiệm XAI và thống kê trên dự báo đã lưu
vẫn chạy trực tiếp được trên GitHub.
