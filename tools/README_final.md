# Thực nghiệm cuối kỳ (bỏ luật hỏng, cải thiện giải pháp, XAI)

Ba file mới: `tools/transforms.py`, `tools/run_final.py`, `tools/README_final.md`.
Thư viện cần thêm: `pip install shap matplotlib` (đã có xgboost, torch, scikit-learn từ trước).

## 0. Kiểm tra hàm biến đổi (vài giây)
```powershell
python tools\transforms.py
```
Kết quả đúng: `neg: khop tac gia 113/113`, `sym: khop tac gia 113/113`, `97 luat goc / 80 luat sach`, dòng bị thay 10766/17393 (61,9%) với bộ gốc.

## 1. Bản bỏ luật Negation hỏng (so sánh với bản gốc)
```powershell
python tools\run_final.py ablation --models xgb --log tools\final_ablation_xgb.txt
python tools\run_final.py ablation --models event,mdrm,html --seeds 3 --horizons 3,30 --log tools\final_ablation_nn.txt
```
Đọc: bảng "97 luật gốc" so với "80 luật sạch" (Consis Negation, ACC theo nhãn đảo), dòng "Chênh Consis (sạch - gốc)".

## 2. Cải thiện giải pháp (huấn luyện có tăng cường, chỉ dùng văn bản train)
```powershell
python tools\run_final.py improve --models xgb --log tools\final_improve_xgb.txt
python tools\run_final.py improve --models mdrm,event --seeds 3 --horizons 3,30 --log tools\final_improve_nn.txt
```
Cấu hình: gốc, +sym, +negc, +add, +sym+negc, +sym+negc+add, và `+negA(giu-ra B)`.
Cột `negB` là Negation dùng nửa luật KHÔNG dùng khi huấn luyện: nếu `negc` tăng mà `negB` không tăng thì mô hình chỉ học thuộc luật, không học nghĩa. Cột `TB4` là Consis trung bình theo định nghĩa của bài báo.

## 3. XAI
```powershell
python tools\run_final.py xai --models xgb --log tools\final_xai_xgb.txt
python tools\run_final.py xai --models event,mdrm,html --horizons 3,30 --seeds 3 --log tools\final_xai_nn.txt
```
- XGBoost: SHAP (top từ, từ của luật Negation chiếm bao nhiêu % |SHAP|, từ nào đóng góp vào dịch chuyển khi biến đổi). Ghi `tools\xai_out\xai_xgb_h{3,7,15,30}_top.csv` và `.png`.
- HTML/MDRM/Event: bỏ từng câu rồi đo độ giảm logit, so câu bị luật Negation thay với câu khác. Ghi ví dụ vào `tools\xai_out\xai_<mo hinh>_h<n>_examples.txt`.

## Lưu ý trung thực
- Mọi số khi chạy `--smoke` (33 văn bản test, 60 văn bản train) chỉ để kiểm tra script, KHÔNG dùng làm kết quả.
- Event cần spaCy + `en_core_web_sm` mới đúng (nếu không là heuristic thô, có cảnh báo trong log).
- `negc`/`negB` là bộ Negation tự tạo từ luật sạch, không phải dữ liệu của tác giả; việc phân loại luật hỏng là đánh giá của người viết báo cáo.

## Đưa lên GitHub
```powershell
git add tools\transforms.py tools\run_final.py tools\README_final.md tools\xai_out tools\final_*.txt
git commit -m "Final-term experiments: clean-rule ablation, consistency training, XAI"
git push origin main
```

## 4. NASDAQ (dữ liệu ngoài bài báo)
```powershell
pip install yfinance
python tools\nasdaq_prepare.py --root "C:\Users\Dell\Downloads\archive (2)\Transcripts" --log tools\nasdaq_prepare_out.txt
python tools\run_final.py nasdaq --models xgb --seeds 10 --log tools\final_nasdaq_xgb.txt
python tools\run_final.py nasdaq --models event,mdrm,html --seeds 3 --horizons 3,30 --log tools\final_nasdaq_nn.txt
```
- `nasdaq_prepare.py` đọc transcript, tải giá Yahoo, ghép nhãn 3/7/15/30 ngày, ghi `tools\nasdaq_docs.pkl` (file nhỏ, gửi lại được) và `tools\nasdaq_prices.csv`.
- `run_final.py nasdaq` huấn luyện trên tập train của bài báo, đánh giá trên NASDAQ: ACC/MCC so với lớp đa số, Consis của Negation (97 luật và 80 luật sạch), Symmetric, Additive. Transitive bỏ qua.
- Hạn chế: NASDAQ chỉ có 10 mã công nghệ (khoảng 188 buổi), tập train của bài báo là 2017-2018 nên việc chia không theo thời gian, và nhãn giá dùng cùng quy tắc ngày của bộ gốc (buổi họp sau giờ đóng cửa như AAPL có thể lệch một ngày).
