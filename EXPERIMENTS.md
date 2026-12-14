# Kết quả thực nghiệm cuối kỳ

## Hai câu hỏi

Thứ nhất, với cùng trạm, cùng thời điểm xuất phát và cùng chân trời, mô hình mới dự báo tốt hơn bản giữa kỳ bao nhiêu? Thứ hai, cải thiện có còn khi chấm trên toàn bộ lịch sử ETTh1/2, ETTm1/2 và trên nhiều khách hàng điện lực? Hai câu hỏi cần hai bảng test riêng.

## Mở rộng dữ liệu

| Dữ liệu gốc | Số chuỗi × mốc | Đích | Mốc train cộng các chuỗi | Số giá trị test ở chân trời chính |
|---|---:|---|---:|---:|
| ETTh1/2 | 2 × 17.420 | OT, H=2 giờ | 24.388 | 6.968 |
| ETTm1/2 | 2 × 69.680 | OT, H=30 bước 15 phút | 97.552 | 27.840 |
| ELD UCI | 370 × 140.256 lần đo 15 phút | Công suất trung bình 6 giờ, H=2 | 1.513.300 mốc 6 giờ | 432.160 |

Bốn CSV ETT chính thức có tổng cộng 174.200 dòng. Bản Zenodo giữa kỳ thiếu phần cuối ETTm2, nên giao thức full đọc trực tiếp dữ liệu từ nhóm phát hành ETT. ELD gốc gồm 51.894.720 giá trị; bộ chạy gộp đúng 24 phép đo thành một giá trị trung bình, giữ đủ 5.844 mốc/khách hàng. Giữ nguyên các số 0, kể cả thời gian trước khi khách hàng bắt đầu hoạt động. UCI biểu diễn công suất bằng kW. Các biến nhiệt độ và giá điện trong bản Zenodo không có trong nguồn UCI; mô hình full ELD chỉ dùng lịch sử phụ tải và lịch. Điểm ELD của hai giao thức không đặt cạnh nhau để tính phần trăm cải thiện.

## Cách chạy và chọn mô hình

- Mỗi chuỗi được chia theo thời gian 70/5/5/20. Phần 70% để fit dự báo thành phần, phần 5% đầu để học tổ hợp hoặc chọn epoch của Transformer, phần 5% sau chọn phương pháp theo MAE, 20% cuối chỉ dùng đánh giá. Các cửa sổ nhãn không vượt biên tập. Khi thời gian tiến lên, mô hình được dùng quan sát mới trước gốc kế tiếp. Các cửa sổ nhãn test full không giao nhau; vài mốc cuối không đủ một chân trời sẽ không tạo thêm cửa sổ. Trong bridge giữ nguyên 48 gốc test của báo cáo.
- Mỗi mô hình tuyến tính học riêng cho từng trạm hoặc khách hàng, dùng toàn bộ cửa sổ train hợp lệ (bước trượt 1). NLinear dùng 96 giá trị mục tiêu gần nhất, trừ quan sát cuối rồi cộng lại sau dự báo. DLinear dùng trung bình trượt 25 bước để tách xu hướng và phần dư; hai ánh xạ tuyến tính dự báo trực tiếp toàn bộ chân trời. Đây là hai bản triển khai theo Zeng và cộng sự, dùng nghiệm bình phương tối thiểu có phạt số nhỏ tương đối 10⁻⁶. So sánh kiến trúc dưới cùng giao thức của dự án, không tuyên bố tái lập thí nghiệm chuẩn của bài báo.
- Ridge lịch dự báo trực tiếp chênh lệch so với giá trị cuối ở từng bước. Đầu vào gồm lịch sử mục tiêu, độ trễ ngày/tuần, lịch giờ và thứ. Trên ETT còn có sáu biến tải tại các mốc đã biết. Ridge lịch được tiếp cận nhiều biến hơn NLinear, DLinear và PatchTST-small. Mọi đặc trưng tương lai chỉ là lịch xác định hoặc giá trị lịch sử.
- Pool mới có sáu phương pháp: giữ giá trị cuối, cùng thời điểm hôm trước, cùng thời điểm tuần trước, NLinear, DLinear, Ridge lịch. Uniform lấy trung bình đều. Stacking học sáu trọng số không âm, tổng bằng 1, bằng cách tối thiểu hóa MAE đã chia độ lệch chuẩn train từng chuỗi trên 5% đầu validation. Ridge-512 và Ridge-full dùng cùng đặc trưng, lịch sử và tập test; Ridge-512 giới hạn đích huấn luyện vào 512 mốc cuối, đặc trưng trễ có thể nhìn về trước đoạn đó.
- Actor-MAE tái sử dụng lớp Actor từ mã gốc. Đầu vào gồm biến động, độ lệch giữa các dự báo và lịch. Softmax đưa đầu ra về sáu trọng số tổng bằng 1. Huấn luyện 250 lần cập nhật, batch 128 trên phần học tổ hợp. Đối chứng TD3 tái sử dụng actor và hai critic của tác giả, dùng 400 lần cập nhật, batch 128, discount 0,9, cập nhật actor trễ, làm trơn hành động đích và cập nhật mềm. Phần thưởng là âm MAE đã chuẩn hóa của tổ hợp. Hành động không làm đổi dữ liệu tương lai; so sánh này đo hiệu quả học trọng số trong môi trường ngoại sinh. Cả hai dùng seed 42, 43, 44. Điểm ensemble được tính sau khi lấy trung bình ba dự báo, khác với lấy trung bình ba MAE.
- PatchTST-small là baseline tự triển khai theo ý tưởng chia patch và dùng chung encoder của Nie và cộng sự. Mô hình chỉ nhìn OT, chia cửa sổ 96 thành 11 patch dài 16, stride 8, chuẩn hóa từng cửa sổ, một tầng encoder 32 chiều và 4 đầu attention. Mỗi seed chạy 6 epoch, batch 128, học trên hai trạm, chọn epoch bằng MAE ở phần 5% đầu validation. Không dùng pretraining. Khác ngân sách huấn luyện, cách giải, tập đặc trưng và lịch trượt nên chỉ so sánh kết quả của những cấu hình cụ thể.
- Dòng selected chọn giữa sáu thành viên, uniform, stacking và actor-MAE trung bình ba seed bằng MAE ở nửa sau validation. TD3 và PatchTST-small là các đối chứng đánh giá riêng. Không chọn lại phương pháp sau khi xem test. Dữ liệu train được sử dụng theo vai trò của từng phần, không đưa nhãn test vào huấn luyện.

## Cùng tập kiểm tra với giữa kỳ

| Bộ dữ liệu | T2f sai phân + Ridge giữa kỳ | Sau hiệu chỉnh giữa kỳ | Đối chứng ngày | Cuối kỳ chọn trên validation | MAE cuối kỳ |
|---|---:|---:|---:|---|---:|
| ETTh | 1,1271 | 1,1216 | 2,4734 | NLinear | 0,6148 |
| ETTm | 1,1023 | 1,0657 | 2,2802 | Stacking | 0,8547 |
| ELD MT_211 | 67,7599 | 62,3781 | 14,8353 | Actor-MAE | 12,0027 |

Đối chiếu từng khóa trạm, gốc dự báo và bước, đồng thời kiểm tra nhãn thực khớp nhau. Hai cột giữa kỳ lấy trung bình MAE ba seed. ETTm giảm 19,8% so với bản giữa kỳ đã hiệu chỉnh. Trên ELD, so với baseline ngày mạnh nhất trong báo cáo cũ, mức giảm là 19,1%. Những con số này phản ánh thay đổi đồng thời về dữ liệu train, đầu vào và phương pháp. Để tách tác dụng của dữ liệu, xem cặp Ridge-512/Ridge-full trong bảng tiếp theo.

## Trên toàn bộ chuỗi gốc

Bảng sau dùng MAE test. ETTh và ETTm giữ đơn vị OT, ELD dùng kW. Các mô hình theo từng bộ được chấm trên cùng khóa dự báo.

| Phương pháp | ETTh H2 | ETTm H30 | ELD H2 | ETTh H96 | ETTm H96 |
|---|---:|---:|---:|---:|---:|
| last | 0.994 | 2.047 | 328.046 | 5.689 | 4.109 |
| daily | 2.620 | 2.623 | 40.520 | 3.601 | 2.623 |
| weekly | 4.561 | 4.560 | 55.541 | 4.574 | 4.560 |
| nlinear | 0.625 | 1.195 | 36.321 | 3.184 | 1.884 |
| dlinear | 0.623 | 1.192 | 40.633 | 3.138 | 1.918 |
| ridge_512 | 1.187 | 3.337 | 37.872 | 6.984 | 6.434 |
| ridge_calendar | 0.612 | 1.115 | 33.620 | 3.100 | 1.824 |
| uniform | 1.178 | 1.504 | 67.111 | 3.143 | 1.949 |
| stacked | 0.609 | 1.114 | 38.780 | 3.090 | 1.811 |
| actor_mean | 0.626 | 1.196 | 33.830 | 3.119 | 2.110 |
| TD3 | 0.623 | 1.144 | 35.706 | — | — |
| PatchTST-small | 0.649 | 1.176 | — | 3.753 | 2.013 |
| selected | 0.625 | 1.114 | 33.620 | 3.184 | 1.811 |

Trên ETTh H2, validation chọn NLinear. Stacking và Ridge lịch có MAE test thấp hơn NLinear một chút nhưng giữ nguyên quyết định chọn ban đầu. Trên ETTm H30, stacking đạt MAE 1,114 so với 2,047 của persistence. Tăng số mốc train cho cùng Ridge lịch đưa MAE từ 3,337 về 1,115. Trên ELD, Ridge lịch giảm MAE từ 40,520 của baseline ngày xuống 33,620 và thắng trên 330/370 khách hàng. Phương pháp nhẹ hơn cũng có thể thắng actor và Transformer; trong thí nghiệm này việc học từ nhiều mùa và dùng độ trễ phù hợp đem lại lợi ích rõ hơn việc tăng độ phức tạp.

Với H96, ETTh dự báo 4 ngày, ETTm dự báo 24 giờ. Đây là phép thử riêng về khả năng dự báo xa. Số liệu trong CSV gồm RMSE và sMAPE (thang 0–2, 0/0=0), ngoài MAE. Điểm tổng hợp trên ELD ở đơn vị gốc chịu tác động lớn từ khách hàng có công suất cao. Có thể xem toàn bộ điểm từng khách hàng trong by_series.csv.

## Kiểm tra và giới hạn

- Chênh lệch MAE được tính theo từng gốc rồi lấy trung bình cùng thời điểm qua các trạm. Khoảng bootstrap 95% dùng 1.000 lần lấy mẫu khối thời gian tròn, độ dài khoảng 7 ngày. So với persistence, khoảng cho ETTh H2 là [−0,439; −0,302], cho ETTm H30 là [−1,116; −0,752]. So với seasonal naïve ngày, ELD H2 có khoảng [−8,230; −5,713] kW. Khoảng này có điều kiện trên tập test đã chọn; chưa đánh giá một kịch bản drift sang giai đoạn khác.
- Kiểm tra năm local gốc trên cả ba tập giữa kỳ ở seed 42, chế độ level và delta_ridge, gồm cả trọng số từng gốc. Trên ELD level, SimpleVAR tạo đỉnh trị tuyệt đối khoảng 5,24 tỷ. Bốn mạng neural có đỉnh khoảng 200–216. MAE riêng VAR khoảng 112 triệu, gần bằng MAE của tổ hợp gốc. Điều này xác định được thành phần gây bùng nổ ở lượt đã đo. Đối với delta_ridge, đỉnh của VAR là 288 và MAE 63,24. Hai chế độ thay đổi cả mục tiêu và ridge, vì vậy không quy toàn bộ chênh lệch cho riêng ridge.
- T2f giữa kỳ dùng dữ liệu và code Zenodo. Sáu phương pháp thành phần của bản cuối kỳ và lớp chuẩn hóa trọng số là thay đổi có chủ đích. Kết quả mới nên gọi là mở rộng và đối chứng của T2f. Chênh lệch với số đã công bố trong Bảng 3 của Sousa–Henriques không được quy đổi sang phần trăm do giao thức và thang đo khác nhau.
- Giới hạn còn lại: ELD gộp xuống 6 giờ, chưa thử 370 khách hàng trực tiếp ở tần suất 15 phút; ETT chỉ có hai trạm mỗi tần suất; chưa thực hiện nhiều mốc chia theo năm. Chưa đối chiếu benchmark long-horizon chuẩn trên các mốc 192/336/720.

## Tài liệu và dữ liệu

1. Sousa & Henriques, *T2f: Actor-critic reinforcement learning for time-series forecasting*, Neural Computing and Applications (2026). https://doi.org/10.1007/s00521-026-12209-6
2. Zeng và cộng sự, *Are Transformers Effective for Time Series Forecasting?*, AAAI 2023. https://arxiv.org/abs/2205.13504 · https://github.com/cure-lab/LTSF-Linear
3. Nie và cộng sự, *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers*, ICLR 2023. https://arxiv.org/abs/2211.14730
4. ETT: https://github.com/zhouhaoyi/ETDataset · ELD: https://doi.org/10.24432/C58C86 · Mã T2f: https://github.com/jfpsousa/t2f
