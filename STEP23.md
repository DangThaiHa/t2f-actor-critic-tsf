# Bước 2–3

Giữ nguyên ZIP cuối kỳ, bổ sung reproduction/. Không push GitHub. Chạy từ thư mục này:

```
python -m pip install -r requirements.txt
python -m reproduction.compare --dataset ETTh --rows 128
python -m reproduction.compare --dataset ETTm --rows 512
```

Đã chạy cả hai lệnh trên CPU với NumPy 2.3.5, PyTorch 2.10.0+cpu, seed 42. CSV ETT có sẵn nên không cần pyarrow cho hai lệnh này. Các lệnh cũ cần pyarrow, chưa kiểm tra lại toàn bộ. Mã original.py lấy từ Zenodo, chỉ sửa import và np.asarray. original_helpers.py lấy nguyên từ Zenodo. core.py giữ lớp mô hình từ upstream, sửa batch, delayed update, softmax và chuẩn hóa target action. run.py huấn luyện bốn mạng local bằng MSE, VAR có lịch sử target, chuẩn hóa target theo train, replay theo cửa sổ, reward ensemble trên thang sMAPE phần trăm và wsMAE gốc. Đây là thay đổi gộp, không phải ablation từng thành phần. Không triển khai đầy đủ global pool như sơ đồ paper. So sánh cùng mốc và nhãn test, nhưng khác cách chuẩn hóa target và đầu vào VAR, nên không quy kết mức cải thiện riêng cho TD3. Chưa chạy đủ năm dataset/10 seed, chưa dùng XAI. Persistence vẫn tốt hơn cả hai. Kết quả ở results/step23; không thay thế kết quả cũ.
