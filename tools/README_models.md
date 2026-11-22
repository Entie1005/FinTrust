# Chạy HTML, MRDM, Event, XGBoost trên bộ test FinTrust

Hai file: `tools/fintrust_models.py` (bốn mô hình) và `tools/run_models.py` (chạy 4 kỳ hạn × 10 seed × 5 bộ test, in bảng giống `run_horizons.py`).

## Trạng thái từng mô hình (nói thật)

| Mô hình | Code công khai? | Trong repo này |
|---|---|---|
| XGBoost | thư viện xgboost | giống `run_horizons.py` (TF-IDF 5000 từ, lưới độ sâu × số cây) |
| HTML (Yang 2020) | có, repo `YangLinyi/HTML-...` (code cũ: torchtext, TensorFlow 1, hồi quy volatility) | dùng lại kiến trúc `SelfAttention/TransformerBlock/RTransformer` của tác giả, viết lại cho PyTorch hiện đại, đổi sang phân loại tăng/giảm |
| MRDM (Qin & Yang 2019) | chỉ có dữ liệu, không có code mô hình | **bản dựng lại**: BiLSTM + attention phân cấp (từ → câu → cuộc gọi), chỉ nhánh văn bản (audio không biến đổi được) |
| Event (Ding 2015) | không | **bản dựng lại**: bộ rút sự kiện (chủ ngữ, động từ, tân ngữ) bằng spaCy → Neural Tensor Network → CNN |

Điểm khác với bài báo, cần nói rõ trong báo cáo:
- Bài báo: "all models use the highest performance among ten repeated experiments" (Phụ lục C). Code in cả trung bình ± độ lệch chuẩn lẫn giá trị tốt nhất của ACC.
- Tác giả chưa công bố code huấn luyện bốn mô hình, nên **không thể nói đây là tái hiện Bảng 2**. Đây là bốn mô hình cùng họ, chạy trên đúng 113 văn bản test và bốn bộ biến đổi của tác giả.
- Ba mô hình thần kinh dùng siêu tham số cố định, chưa tinh chỉnh. Chọn checkpoint theo ACC trên val, rồi đến val loss.
- Phần diễn giải thiết kế Event (NTN, CNN) dựa trên ý chính bài Ding 2015 mà mình nhớ; hãy đối chiếu với bài gốc trước khi mô tả trong báo cáo.

## Cài đặt (PowerShell, trong thư mục repo)

```powershell
.\.venv\Scripts\Activate.ps1
# nếu báo lỗi ExecutionPolicy:  Set-ExecutionPolicy -Scope Process Bypass   rồi chạy lại dòng trên
pip install torch transformers spacy xgboost scikit-learn pandas
python -m spacy download en_core_web_sm
```

## Chạy thử trước (dữ liệu nhỏ trong repo, vài phút, không cần giá hay pickle)

```powershell
python tools\run_models.py --smoke --models xgb,html,mdrm,event --encoder hash --seeds 2 --max_sents 60
```
Kết quả thử này **không có ý nghĩa thống kê** (train chỉ 60 văn bản). Nó chỉ chứng tỏ code chạy.

## Chạy thật (cần `tools\prices_close.csv` và `C:\Users\Dell\ACL2019\dataset_n3.pkl` như `run_horizons.py`)

Chạy từng mô hình một, bắt đầu bằng kỳ hạn 3 ngày và ít seed để đo thời gian:

```powershell
python tools\run_models.py --models xgb   --log tools\models_xgb_out.txt
python tools\run_models.py --models event --horizons 3 --seeds 2 --log tools\models_event_test.txt
python tools\run_models.py --models mdrm  --horizons 3 --seeds 2 --log tools\models_mdrm_test.txt
python tools\run_models.py --models html  --horizons 3 --seeds 2 --encoder roberta-base --log tools\models_html_test.txt
```
Khi thời gian chấp nhận được, bỏ `--horizons 3 --seeds 2` để chạy đủ (4 kỳ hạn, 10 seed). Dùng `--log`, không dùng `>` (PowerShell 5 ghi UTF-16, đã làm hỏng `plot_figures.py` trước đây).

Tùy chọn hữu ích: `--max_sents 120` (số câu tối đa mỗi văn bản, giảm xuống 60 để nhanh hơn), `--encoder bert-large-uncased-whole-word-masking` (đúng bản HTML gốc, nặng hơn nhiều), `--glove đường_dẫn\glove.6B.100d.txt` (cho MRDM).

## Thời gian (ƯỚC LƯỢNG THÔ, chưa đo trên dữ liệu thật)

- HTML: bước nặng nhất là mã hóa khoảng 100 nghìn câu bằng RoBERTa. CPU laptop có thể mất vài chục phút đến hơn một giờ cho lần đầu, rồi được lưu cache (`tools\cache`) nên các lần sau gần như tức thì. GPU (Google Colab) chỉ vài phút.
- MRDM và Event: huấn luyện trên CPU có thể mất vài phút mỗi seed. 10 seed × 4 kỳ hạn có thể vài giờ. Chạy `--seeds 2 --horizons 3` trước để đo.
- Event: spaCy rút sự kiện lần đầu vài phút, có cache.

## Đọc kết quả

- Mỗi seed in "tỉ lệ đoán tăng". Nếu gần 0,00 hoặc 1,00 thì mô hình đoán gần như một lớp. Khi đó Consis của Symmetric, Additive, Transitive sẽ gần 1,0 và Negation gần 0 một cách tầm thường. Đừng diễn giải như "mô hình nhất quán".
- Dòng "hiệu" so với lớp đa số: nếu không dương thì mô hình chưa hơn việc luôn đoán lớp đa số.
- `--json` ghi toàn bộ kết quả theo seed để vẽ hình.
- Cache nằm ở `tools\cache` (nên thêm vào `.gitignore`, file có thể vài trăm MB).

## Cap nhat (ban moi)
- Event: loss co trong so lop (`balanced = True`) de tranh viec du doan gan nhu toan mot lop; chon checkpoint theo ACC can bang tren val.
- Event/MDRM: tuy chon `--glove glove.6B.100d.txt` (Event dung d=100 khi co GloVe).
- Sua loi `Tee ... isatty` khi chay HTML.
- Ket qua HTML la TRUNG BINH 10 seed (bai bao bao cao best-of-10); cac mo hinh HTML/MRDM/Event la tai cai dat, khong phai ma goc cua tac gia.