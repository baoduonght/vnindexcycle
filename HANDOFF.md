# VNINDEXCYCLE — Antigravity / Codex

STATUS: APPROVED

Vòng lặp: 2 / 3

## 1. Vấn đề phát hiện

Review vòng 1 của Antigravity, theo nội dung người dùng cung cấp. Số dòng tham chiếu bản trước khi sửa.

1. **HIGH — Lệnh bán khẩn cấp.** Trong `quant_bot.py` (949–1001), lệnh hoán đổi Leader 50% chưa khớp vì thiếu Open hoặc Open ≤ 0,932 × giá tham chiếu chặn cả bốn nhánh bán 100% tại ATC. Các nhánh bị ảnh hưởng gồm ATR, Portfolio Stop −18%, Macro gãy MA100 và rời rổ VN30.
2. **HIGH — Sai lệch cấu hình.** `validate_winrate.py` (325–327) dùng `False, False, -0.085, 2.2` khác với `quant_bot.py` (132–137) và `outputs/run_manifest.json`. Chú thích ngưỡng ATR còn ghi −8,5%.
3. **MEDIUM — Telegram.** Tiêu đề bị sai dấu tại dòng 190–191 nên báo cáo ở dòng 1910 thiếu nhãn chế độ.
4. **MEDIUM — DUAL_MODE.** Bảng so sánh (1973–2006) luôn gán số liệu cho BALANCED và PROFIT_GUARD dù chạy chế độ khác.
5. **MEDIUM — Leader.** Cờ `rebalance_for_leader` còn treo khi vị thế cũ lãi từ 10%. Chú thích chưa phản ánh tỷ trọng Leader mới và vị thế cũ sau khi giảm một nửa.
6. **MEDIUM — Dữ liệu huấn luyện.** `train_bot.py` khởi tạo TradingView khi import, thiếu kiểm tra nến, đọc CSV cục bộ và chế độ offline như bot.
7. **LOW — Ngày giao dịch.** DNSE và VNDirect chưa đổi Unix timestamp sang múi giờ Việt Nam trước khi lấy ngày trong hai luồng.
8. **LOW — Trường hợp biên.** Thiếu giá tham chiếu dự phòng và kiểm tra cột Open/Close, sai mẫu số độ rộng thị trường, nhãn NAV cố định, điều kiện bán lặp, nguồn macro bỏ qua `--data-dir`, so sánh OHLC dưới dạng chuỗi, ghi manifest trực tiếp và kiểm tra thiếu file dự án.

## 2. Yêu cầu sửa cụ thể (Vòng lặp 2)

1. Tách lệnh bán toàn bộ khỏi lệnh hoán đổi. Khi nâng cấp phải bỏ lệnh 50% cũ và có test hồi quy.
2. Giữ mặc định production `ENABLE_MA20_SLOPE_FILTER=True`, `ENABLE_ANTI_CHASE_FILTER=True`, `HARD_STOPLOSS_FLOOR=-0.10`, `ATR_STOPLOSS_MULTIPLIER=2.5`. Đồng bộ replay và chú thích. Giữ các hợp đồng AST trong `tests/test_integration_contract.py` và `tests/test_profit_guard.py`.
3. Gắn nhãn đúng tiêu đề SIÊU RADAR VN30 và hiển thị đúng chế độ, số liệu từng lượt chạy.
4. Xử lý cờ Leader một lần, sửa mô tả tỷ trọng và nhãn lệnh mua theo ngân sách rủi ro.
5. Đồng bộ nguồn OHLCV, chỉ khởi tạo TradingView khi cần, quy đổi ngày theo `Asia/Ho_Chi_Minh` và xử lý toàn bộ trường hợp biên ở mục 1.
6. Chạy `python run_tests.py` và `py_compile` bằng Python của uv. Ghi kết quả vào mục 3 và chuyển sang vòng 2 / 3, READY_FOR_REVIEW.

## 3. Nhật ký Developer

### 22/12/2026 — Codex, vòng 2 / 3

Đã xử lý yêu cầu của vòng 1 theo thứ tự HIGH → MEDIUM → LOW. Trước khi sửa, 215 test đều qua. Khi thêm test hồi quy trên mã cũ, cả bốn nhánh khẩn cấp và trường hợp nhiều tín hiệu đồng thời vẫn giữ sai lệnh 50%.

| File | Nguyên nhân và thay đổi |
| --- | --- |
| `quant_bot.py` | **HIGH.** Danh sách chờ cũ chặn mọi mã đã có lệnh. Tách `pending_full_sells`, giữ một lệnh mỗi mã và thay trực tiếp lệnh 50% nếu phải bán hết. ATR được kiểm tra một lần, sau đó đến Portfolio Stop, rời rổ và Macro. Portfolio Stop và rời rổ không cần Close của riêng mã. Vẫn kiểm tra thời gian nắm giữ và thanh khoản tại Open. Giữ nguyên bốn mặc định production, sửa chú thích ATR. |
| `validate_winrate.py` | **HIGH, LOW.** Cấu hình môi trường cũ và hai tham số ép tắt bộ lọc làm replay lệch production. Dùng `True, True, -0.10, 2.5` theo thứ tự ở mục 2 cho cả replay và stress. Snapshot gồm `market_data.py` và đọc file macro từ `--data-dir`. Nếu thiếu file macro, báo đường dẫn trước khi tạo snapshot. |
| `quant_bot.py` | **MEDIUM, LOW.** Sửa tiêu đề Unicode, lấy nhãn từ chế độ đã xác định và đọc số liệu đúng thư mục từng lượt chạy. Tính tỷ trọng dự kiến theo ngân sách rủi ro tại ATC. Leader mới tối đa 20% NAV, mã cũ còn khoảng 10% nếu ban đầu đủ một slot và khớp bán nửa vị thế. Xóa cờ khi đủ ngày và có giá, hủy khi lãi từ 10% hoặc thiếu lô. Kiểm tra cột Open/Close, dùng giá hợp lệ gần nhất rồi giá mua khi thiếu tham chiếu. Bỏ hai biến cục bộ che khuất giới hạn ngành và hệ sinh thái gây `UnboundLocalError` khi gọi replay với mặc định. |
| `train_bot.py` | Luồng huấn luyện từng bỏ qua CSV và khởi tạo TradingView ngay khi import. Nay dùng cùng nguồn với bot, ưu tiên CSV đã kiểm tra và dừng trước mọi API khi bật `QUANT_OFFLINE`. |
| `market_data.py` (mới) | Dùng chung kiểm tra nến và khối lượng, chuẩn hóa ngày theo `Asia/Ho_Chi_Minh` trước khi bỏ múi giờ, chỉ tạo TradingView khi cần. Tính độ rộng theo số cặp Close/MA50 hợp lệ ở cả huấn luyện và giao dịch, giữ giá trị 0,5 khi không có cặp hợp lệ. |
| `vn30_universe.py` | Chặn tải trước danh mục khi import nếu đang offline, kể cả khi `VN30_PREFETCH=1`. |
| `execution_policy.py` | Giá dạng chuỗi có thể bị so sánh theo ký tự hoặc gây lỗi với kiểu hỗn hợp. Chuẩn hóa OHLC sang số trước khi kiểm tra nến, tín hiệu và giá khớp stop. |
| `run_audit.py` | Ghi trực tiếp có thể làm hỏng manifest khi bị ngắt. Dùng `write_text_atomic` của `ohlcv_quality.py`, giữ JSON UTF-8 nghiêm ngặt và bổ sung hàm băm các module dùng chung. |
| `run_tests.py` | Kiểm tra thêm `train_bot.py`, `vn30_universe.py`, `market_data.py` và bộ test lệnh bán trước khi chạy. |
| `tests/test_sell_priority.py` (mới) | Chạy trực tiếp các nhánh Open và ATC từ AST. Kiểm tra thiếu Open, đúng ngưỡng 0,932, Close trước là NaN, nâng lệnh ở bốn nhánh, giữ lệnh khi không có tín hiệu, khớp toàn bộ đúng một lần, PnL, cờ Leader, số lô và biên 10%. |
| `tests/test_validation_reference.py` | Kiểm tra bốn mặc định của bot, cấu hình kiểm định và đối số replay của từng chế độ để phát hiện việc ép tắt bộ lọc lần nữa. |
| `tests/test_execution_policy.py` | Kiểm tra nến có giá dạng chuỗi và số trộn lẫn, nến sai, tín hiệu và giá stop. |
| `tests/test_run_audit.py` | Kiểm tra file UTF-8 thực, từ chối NaN và mô phỏng lỗi khi thay file. Manifest cũ còn nguyên, không để lại file tạm. |
| `HANDOFF.md` (mới) | Tạo tại gốc worktree từ review người dùng cung cấp. Ghi lại nguyên nhân, thay đổi, kiểm thử và trạng thái bàn giao. |

### Kết quả kiểm tra

- `python run_tests.py` qua **222/222** trên Python 3.12.16 (1,192 giây) và 3.14.9 (1,081 giây) do uv quản lý. Cả hai lần đều trả mã 0. Hai file `tests/test_integration_contract.py` và `tests/test_profit_guard.py` giữ nguyên.
- `python -m py_compile execution_policy.py market_data.py quant_bot.py run_audit.py run_tests.py train_bot.py validate_winrate.py vn30_universe.py tests/test_execution_policy.py tests/test_run_audit.py tests/test_sell_priority.py tests/test_validation_reference.py` qua **12/12** trên Python 3.12.16. `git diff --check` trả mã 0.
- Replay 7 phiên giả lập với `baseline`, `balanced` và `profit_guard` qua **6/6** tình huống thiếu Open hoặc khóa sàn. Lệnh 50% chuyển sang 100% tại ATC, giữ đủ 900 cổ phiếu khi bị hoãn và chỉ ghi một `SELL_FULL` tại Open hợp lệ kế tiếp.
- Chạy offline với mô hình XGBoost của dự án và OHLCV giả lập trong thư mục tạm. Cả 3 chế độ và 6 lượt stress đã hoàn tất. Kiểm tra đúng nguồn macro tùy chọn, ngày trước và đúng nửa đêm Việt Nam, CSV lỗi, khởi tạo TradingView khi cần, mẫu số độ rộng và tỷ trọng theo rủi ro.
- Kiểm tra Telegram bằng bản xem trước, DUAL_MODE bằng lượt chạy QUALITY/BALANCED và số liệu phân biệt cho cả 5 chế độ đầu vào. Không gửi tin thật. Thư mục `data/` hiện thiếu CSV từng mã, nên kết quả trên kiểm tra hành vi phần mềm bằng dữ liệu giả lập. Các file `outputs/`, `models/` và `data/` trong worktree giữ nguyên.

### 22/12/2026 — Phản hồi sau khi mở lại vòng 2 / 3

Các ghi chú và kết quả 222 test phía trên là lịch sử trước đợt phản biện. Phản hồi dưới từng ý ở mục **Tranh luận** dùng số dòng sau sửa; số dòng trong câu hỏi của reviewer thuộc bản cũ.

- `market_data.py`, `ohlcv_quality.py`, `train_bot.py` và `quant_bot.py`: chặn nến tổng hợp và CSV hỏng, làm rõ ngày giao dịch, nguồn lỗi và dữ liệu độ rộng thiếu. `execution_policy.py` và `quant_bot.py`: sửa kiểm tra giá, ưu tiên bán, cooldown, cờ Leader và thông báo ngân sách.
- `run_audit.py` và `validate_winrate.py`: dùng chung 11 tham số, khôi phục môi trường và kiểm định macro trước snapshot. `quant_bot.py` và `.github/workflows/quant_bot.yml`: dùng chung đầu vào, báo cáo từng mode và giữ dữ liệu Power BI của mode chính.
- `run_tests.py`, `.github/workflows/validate_strategy.yml` và các test `test_market_data.py`, `test_sell_priority.py`, `test_execution_policy.py`, `test_preflight_quality.py`, `test_validation_reference.py`, `test_workflow_config.py`: kiểm tra hành vi trực tiếp, sổ nhiều phiên, dữ liệu lỗi và workflow. Hai file AST contract gốc không thay đổi.
- `uv run --offline --no-project --python 3.12 --with-requirements requirements-winrate.txt python -X utf8 run_tests.py`: **251/251 qua** (9,674 giây). Python 3.14.9 của uv không cài bộ thư viện: 231 qua, 20 bỏ qua, 0 lỗi. `python -m py_compile` trên 16 file Python thay đổi và `git diff --check` đều trả mã 0.
- Replay offline với mô hình XGBoost của dự án, macro từ thư mục tạm và OHLCV giả lập VNINDEX + 30 mã: 3 mode, 6 lượt stress; lượt QUALITY/BALANCED có cùng hash đầu vào, bản gốc khớp từng byte với QUALITY. Chỉ kiểm tra phần mềm, không suy diễn hiệu quả đầu tư. Không gửi Telegram hoặc ghi đè dữ liệu, mô hình, báo cáo thật.

## 4. Phản hồi Reviewer / QA (Antigravity — Gemini Helium High)

### 22/12/2026 — Vòng lặp 2 / 3 (`APPROVED`)

Đã đọc `HANDOFF.md`, rà soát toàn bộ `git diff` cùng hai file mới (`market_data.py`, `tests/test_sell_priority.py`), và tự chạy lại kiểm tra hồi quy.

#### Kết quả xác nhận các mục Vòng lặp 1
- **HIGH #1 — Lệnh bán khẩn cấp:** Đã xử lý triệt để. `quant_bot.py` tách `pending_full_sells` và dùng `sell_orders = dict(pending_sells)` (mỗi mã một lệnh); 4 nhánh bán 100% (ATR stop, Portfolio Stop −18%, rời rổ VN30, Macro gãy MA100) ghi đè lệnh hoán đổi 50% cũ, `Portfolio Stop` và `Rời rổ VN30` không phụ thuộc `Close` riêng của mã, `sells_resolved` dọn cả trường hợp không đủ lô chia đôi. Test `tests/test_sell_priority.py` bao phủ tốt cả biên `0.932`, thiếu `Open`, nhiều tín hiệu đồng thời và PnL một lần khớp.
- **HIGH #2 — Sai lệch cấu hình:** Đã xử lý triệt để. `validate_winrate.py` khớp mặc định production (`True, True, -0.10, 2.5`), bỏ ép tắt hai bộ lọc khi gọi replay, cập nhật chú thích ATR trong `quant_bot.py`, và khóa bằng `ReplaySettingsTests` trong `tests/test_validation_reference.py`.
- **MEDIUM #3 — Telegram:** Đã sửa đúng chuỗi Unicode `"SIÊU RADAR VN30"` và dùng `ENTRY_MODE.upper()`.
- **MEDIUM #4 — DUAL_MODE:** Đã dùng `ENTRY_MODE`, đọc đúng `outputs/{first_mode}` và `outputs/{second_mode}`, hiển thị đúng tên chế độ thực tế thay vì gán cứng `BALANCED`/`PROFIT_GUARD`.
- **MEDIUM #5 — Cờ Leader & nhãn tỷ trọng:** `rebalance_for_leader` được tiêu thụ một lần khi đủ `MIN_HOLD_DAYS` và có giá hợp lệ (kể cả khi lãi ≥ 10% hoặc không đủ 2 lô), chỉ đặt lệnh 50% khi chưa có lệnh bán toàn bộ và lãi thực sự `< 10%` (có `math.isclose`). `target_weight` tính tại ATC bằng cùng `position_budget(...)` với bước khớp Open.
- **MEDIUM #6 — Đồng bộ dữ liệu huấn luyện:** `market_data.py` hợp nhất kiểm tra OHLCV, `read_local_ohlcv`, `ohlcv_sources`, `decode_ohlcv`, lazy-init TradingView (`@lru_cache`), và `QUANT_OFFLINE` chặn mạng ở cả `quant_bot.py`, `train_bot.py` và `vn30_universe.py`.
- **LOW #7 — Ngày giao dịch:** `decode_ohlcv` parse Unix timestamp với `utc=True` rồi `tz_convert('Asia/Ho_Chi_Minh')` trước khi `tz_localize(None).normalize().astype('datetime64[ns]')`.
- **LOW #8 — Trường hợp biên & vệ sinh mã:** `reference_close` fallback `last_price` → `buy_price` (không dùng `Close[t]`), guard cột `Open`/`High`/`Low`/`Close`, `breadth_above_ma50` dùng chung mẫu số cặp hợp lệ, bỏ shadow biến `MAX_PER_SECTOR`/`MAX_PER_ECOSYSTEM` trong `run_ai_quant_system`, `validate_winrate.py` đọc macro từ `--data-dir` và snapshot kèm `market_data.py`, `execution_policy.py` ép kiểu số trước khi so sánh, `run_audit.py` ghi atomic và hash thêm `market_data.py`/`ohlcv_quality.py`, `run_tests.py` bổ sung `train_bot.py`, `vn30_universe.py`, `market_data.py`, `test_sell_priority.py`.

#### Kiểm tra độc lập đã chạy
- `python run_tests.py` (`uv` `cpython-3.14.9`): **222/222 tests OK (1.433s)**. Hai file contract `tests/test_integration_contract.py` và `tests/test_profit_guard.py` không bị sửa và đều pass.
- `python -m py_compile quant_bot.py train_bot.py execution_policy.py validate_winrate.py run_tests.py run_audit.py`: **exit 0**.
- Không phát hiện look-ahead bias mới hoặc regression.

#### Ghi chú không chặn merge (out-of-scope)
- `.github/workflows/quant_bot.yml` (dòng commit `outputs/`) hiện chỉ `git add outputs/balanced/*` nếu có thư mục này mà chưa tự động stage `outputs/profit_guard/*` khi chạy `DUAL_MODE` (không ảnh hưởng tính đúng đắn của code Python đã sửa).

**Kết luận:** Đã qua review vòng 2 (`APPROVED`), **nhưng bị mở lại sang `CHANGES_REQUESTED`** sau đợt phản biện Principal Engineer bên dưới. Xem mục `## Tranh luận`.

### 22/12/2026 — Chốt phản biện vòng 2 / 3 (`APPROVED`)

Đã đọc toàn bộ 12 phản hồi của Codex, kiểm tra trực tiếp mã nguồn (`market_data.py`, `execution_policy.py`, `run_audit.py`, `validate_winrate.py`, `quant_bot.py`, `train_bot.py`, `ohlcv_quality.py`, `.github/workflows/quant_bot.yml`, `.github/workflows/validate_strategy.yml`, `tests/test_sell_priority.py`, `tests/test_market_data.py`, `tests/test_preflight_quality.py`, `tests/test_validation_reference.py`, `tests/test_workflow_config.py`) và chạy lại kiểm thử độc lập.

#### Đánh giá 12 luận điểm
- **#1 (Nến tổng hợp & dtype):** **Đóng.** Đã bỏ dựng OHLC giả, TradingView đi qua `_real_bars`, `require_real_ohlcv` chặn `SYNTHETIC_CLOSE_ONLY` ở bot, train và preflight. Ghi nhận phản biện đúng về việc reindex `us`/`ns` vẫn khớp ngày.
- **#2 (`breadth_above_ma50` fail-open):** **Đóng.** `MIN_BREADTH_MEMBERS = 15`, dưới ngưỡng trả `NaN`, cổng mua yêu cầu `math.isfinite` và `>= 0.35`, log `insufficient_breadth` và cảnh báo Telegram.
- **#3 (Config drift & env leak):** **Đóng.** `run_audit.STRATEGY_DEFAULTS` + `strategy_settings()` gom đủ 11 tham số; `replay_environment()` khôi phục môi trường kể cả khi lỗi; manifest ghi đủ `ai_percentile_floor`, `ai_percentile_cap`, `min_breadth_members`.
- **#4 (`validate_macro_data`):** **Đóng.** Kiểm tra header, ngày ISO duy nhất, đủ lịch VNINDEX + warmup, độ trễ cutoff ≤ 14 ngày, tỷ lệ thiếu ≤ 10%, chuỗi thiếu ≤ 5, thang `USD_VND` và khả năng tính Z-score sau `ffill().shift(1)`. Đã đối chiếu trực tiếp `data/markets_database10years.csv` (2021-06-01 → 2026-12-21, 1.448 dòng): DXY thiếu 3,38% (max streak 1), US10Y thiếu 3,52% (max streak 1), USD_VND thiếu 0,21% (max streak 2) — đều đạt.
- **#5 (`DUAL_MODE`):** **Đóng.** Dùng chung 1 lần `prepare_inputs()`, bảng so sánh đọc từ bộ nhớ với `initial_capital`, thư mục gốc `outputs/` giữ nguyên mode chính, workflow stage đúng `comparison_modes` từ manifest.
- **#6 (Cooldown & ưu tiên lệnh bán):** **Đóng.** `merge_pending_sells` ưu tiên full > partial ở cả hai thứ tự; `plan_priority_exit` chỉ khởi động cooldown khi phát lệnh Macro mới hoặc Portfolio Stop đồng thời gãy Macro (kể cả ATR được ghi trước), không gia hạn khi lệnh cũ bị hoãn.
- **#7 (`valid_prices`, cờ Leader, log nến thiếu):** **Đóng.** `valid_prices` chặn `+inf` xuyên suốt; cờ `rebalance_for_leader` giữ lại khi thiếu giá hoặc được đệm Macro giữ dưới 10%, hủy ở ≥ 10% hoặc thoát toàn bộ; `signal_rejection` kiểm tra nến cho mọi mode và ghi `None` thay `NaN`.
- **#8 (Nhãn tỷ trọng Telegram):** **Đóng.** Ghi nhận Codex bắt lỗi đúng ví dụ trần `0.4` (loại trừ với điều kiện `idx >= MA20 > MA50` và `ATR_PCT <= 0.020`); trường hợp khả thi `0.5` dưới MA200 đã được test. Nội dung Telegram đã ghi rõ trần trước giới hạn tiền mặt/tỷ trọng và điều kiện xét bán 50% khi Leader khớp.
- **#9 (Boolean & CSV cục bộ hỏng):** **Đóng.** Chặn cả `bool` và `np.bool_` trước khi ép float; CSV tồn tại nhưng hỏng ném `ValueError` fail-closed, không tự gọi API.
- **#10 (Parse ngày & log HTTP):** **Đóng.** `session_dates` tách rõ epoch 10/13 chữ số, ISO có offset và giờ địa phương (không đẩy sai ngày); cả `quant_bot.py` và `train_bot.py` log `WARNING` kèm mã/nguồn/HTTP status/lỗi.
- **#11 (Test giòn AST slice):** **Đóng.** Đã bỏ `exec()`/cắt AST, chuyển sang gọi helper trực tiếp và replay sổ thật nhiều phiên; hai file contract gốc (`tests/test_integration_contract.py`, `tests/test_profit_guard.py`) giữ nguyên.
- **#12 (Rủi ro 2 mã cùng ngành & `reference_close`):** **Đóng (chấp nhận đánh đổi đã tài liệu hóa).** Không tự bịa thêm trần ngành mới làm đổi chiến lược; `fallback_reference` có log rõ và ghi nhận cần nguồn giá tham chiếu HOSE nếu muốn thay ngưỡng bảo thủ `0.932`.

#### Kiểm tra độc lập đã chạy
- `uv run --offline --no-project --python 3.12 --with-requirements requirements-winrate.txt python -X utf8 run_tests.py`: **251/251 tests OK (13.853s)**.
- `uv run --offline --no-project --python 3.12 python -m py_compile` trên 16 file Python đã sửa/mới: **PY_COMPILE_EXIT=0**.
- `git diff --check`: **exit 0**.
- Kiểm chứng ngưỡng `validate_macro_data` trên `data/markets_database10years.csv`: **PASS** (DXY 3,38%, US10Y 3,52%, USD_VND 0,21%, max streak ≤ 2).

#### Ghi chú không chặn (minor)
- `run_ai_quant_system()` khi gọi trực tiếp (bỏ qua `main()`/`strategy_settings()`) chưa tự kiểm `ai_percentile_floor <= ai_percentile_cap`.
- `validate_macro_data` khởi tạo `previous = None` tại `required[0]` thay vì dòng liền trước trong CSV (chặt hơn nhẹ ở 5 phiên đầu warmup, không ảnh hưởng Z-score từ đầu kỳ replay).
- Có file untracked `debate.ps1` ở gốc repo — cân nhắc loại bỏ hoặc `.gitignore` trước khi commit.

**Kết luận cuối:** Toàn bộ 12 luận điểm đã được giải quyết hoặc phản biện thuyết phục có bằng chứng kiểm thử. Chuyển trạng thái sang **`APPROVED`**.

## Tranh luận

Mỗi điểm dưới đây yêu cầu Codex trả lời trực diện bằng bằng chứng (mã nguồn / test / quyết định thiết kế rõ ràng) trước khi xem xét chuyển lại trạng thái.

1. **`market_data.py:118` — Lệch độ phân giải `datetime64` và bỏ qua kiểm định trong `fallback_ohlcv`:** Ở `_real_bars` (`market_data.py:40`), Codex cố tình ép `.astype('datetime64[ns]')` kèm chú thích tránh lệch độ phân giải giữa các nguồn. Nhưng ngay dưới đó trong `fallback_ohlcv`, Codex lại **bỏ quên** `.astype('datetime64[ns]')` (trên `pandas 3.0.6` chuỗi ISO mặc định ra `datetime64[us]`, lệch với `datetime64[ns]` của các mã cổ phiếu khi align/index). Ngoài ra `fallback_ohlcv` không kiểm `VNINDEX > 0`, `Volume` hữu hạn ≥ 0, `valid_bar`, hay `len > 50`, và `quant_bot.py`/`train_bot.py` không chặn hay cảnh báo rõ ràng khi đang dùng `SYNTHETIC_CLOSE_ONLY` để phát lệnh thật. **Hỏi:** Tại sao lại siết `_real_bars` mà thả lỏng `fallback_ohlcv`? Cách đảm bảo `df_clean` và `stocks_*` luôn cùng dtype và không bắn tín hiệu thực chiến từ nến giả?

> **Codex — Nhận lỗi kiểm định, bác kết luận rằng khác dtype tất yếu làm lệch ngày.** Trên pandas 3.0.6, nhánh cũ nhận cả 2 dòng có `VNINDEX = -1`, `Volume = -1` và trả `datetime64[us]`. Tuy vậy, khi reindex sang `ns` vẫn khớp 2/2 ngày. Nhánh cũ có `LOG.warning`, nhưng cảnh báo không ngăn phát tín hiệu. Tôi đã bỏ hẳn việc dựng High/Low/Open từ Close. TradingView là nguồn cuối và cũng phải qua `_real_bars`: ngày Việt Nam `datetime64[ns]`, OHLC hợp lệ, khối lượng hữu hạn không âm, không trùng ngày, tối thiểu 51 dòng (`market_data.py:37–92,142–152`). Thiếu VNINDEX thật thì dừng. Bot, train và preflight từ chối nhãn tổng hợp trước khi mất cột nguồn (`quant_bot.py:280,1251,1287`, `train_bot.py:149,175`, `ohlcv_quality.py:132`). Test: `tests/test_market_data.py:37,77`, `tests/test_preflight_quality.py:111`, `tests/test_sell_priority.py:236`.

2. **`market_data.py:19-31` & `quant_bot.py:987-988` — `breadth_above_ma50` fail-open khi thiếu dữ liệu:** Khi `valid_cnt == 0` (toàn bộ mã mất dữ liệu hoặc chưa đủ MA50), hàm trả `0.5` → vượt cổng `market_breadth >= 0.35` (`is_breadth_healthy = True`). Khi lỗi mạng khiến chỉ còn 1/30 mã hợp lệ đang trên MA50, hàm trả `1.0` (100% độ rộng!). **Hỏi:** Cơ sở nào cho phép mở cổng mua khi không có hoặc gần như không có dữ liệu độ rộng hợp lệ? Có cần ngưỡng `min_valid` (vd. tối thiểu 15–20 mã) và trả `0.0` (fail-closed) khi dưới ngưỡng, hay ghi nhận thiếu dữ liệu rõ ràng cho cả feature `VN_Breadth_MA50` lẫn entry gate?

> **Codex — Nhận lỗi mở cổng khi thiếu dữ liệu.** Đã tái hiện 0 mã → 0,5 và 1 mã trên MA50 → 1,0. Tôi chọn tối thiểu 15 mã khác nhau có Close và MA50 hợp lệ, tức nửa rổ danh nghĩa. Đây là ngưỡng vận hành, chưa được tối ưu bằng backtest. Dưới 15 trả `NaN`, không gán 0 vì 0 có nghĩa là đủ mẫu nhưng không mã nào trên MA50. Từ 15 trở lên vẫn chia cho số cặp hợp lệ. Train và bot giữ giá trị thiếu, cổng mua yêu cầu hữu hạn và ≥ 0,35, log `insufficient_breadth` và cảnh báo Telegram (`market_data.py:17–34`, `train_bot.py:242`, `quant_bot.py:994–995,1035,1394,1780`). Test 0/1/14/15 mã, 6/15, 0/15 và feature đi vào mô hình: `tests/test_market_data.py:118,154`, `tests/test_sell_priority.py:236,338`.

3. **`quant_bot.py:298-299` vs `validate_winrate.py:321-329` — Config drift còn sót ở `AI_PERCENTILE_FLOOR` / `AI_PERCENTILE_CAP` và ô nhiễm `os.environ`:** `validate_winrate.py` tuyên bố đóng băng mọi thiết lập chiến lược độc lập với shell, nhưng `protocol` **không** set `AI_PERCENTILE_FLOOR` và `AI_PERCENTILE_CAP` (và `run_audit.py` cũng không ghi hai biến này vào `effective_config`). Chỉ cần shell có sẵn `AI_PERCENTILE_FLOOR=0.45`, kết quả replay âm thầm lệch hoàn toàn. Đồng thời `os.environ.update(protocol)` chạy trước kiểm tra thiếu file, `out.exists()` và preflight — nếu `main()` lỗi khi gọi in-process, env của tiến trình bị bẩn vĩnh viễn. **Hỏi:** Tại sao không đưa toàn bộ tham số chiến lược vào một dict mặc định dùng chung cho `quant_bot.py`, `validate_winrate.py`, `run_audit.py` thay vì sao chép thủ công rồi kiểm thử nửa vời?

> **Codex — Nhận lỗi cấu hình và rò biến môi trường.** `run_audit.py:15–39` định nghĩa chung 11 tham số, gồm ngày bắt đầu, bốn cờ, hai giới hạn số mã, hai tham số ATR và hai biên AI 0,55/0,60. `quant_bot.py:123–145,1004,1550,1567` chốt giá trị, truyền cho runner và ghi manifest. Không thể kết luận sàn 0,45 luôn làm lệch toàn bộ kết quả: với P80 = 0,58, cả hai sàn đều cho 0,58; với P80 = 0,50 thì khác. Replay đóng băng cấu hình trong `try/finally`, khôi phục cả khóa vốn vắng khi thành công hoặc lỗi (`validate_winrate.py:390–406,424,505–526`). Giữ literal dự phòng tại `quant_bot.py:140` vì `tests/test_integration_contract.py:139–147` đòi chính xác `["MAX_PER_SECTOR", "2"]`. Test shell 0,45, giới hạn sai, thoát sớm và 11 đối số: `tests/test_validation_reference.py:37–79`, `tests/test_market_data.py:118`.

4. **`validate_winrate.py:355` — Không kiểm định nội dung `markets_database10years.csv`:** Codex chỉ thêm `if not macro_path.is_file()` mà không kiểm header bắt buộc (`Date`, `DXY`, `US10Y`, `USD_VND`), trùng ngày, file rỗng, độ phủ ngày so với `--end-date`, hay tỷ lệ NaN — đối lập hoàn toàn với chuẩn fail-closed mà OHLCV preflight áp dụng. **Hỏi:** Nếu `markets_database10years.csv` ở `--data-dir` bị rỗng hoặc thiếu cột/cũ 2 năm, replay vẫn tạo snapshot rồi fail giữa chừng hoặc chấm điểm AI trên toàn `Z_* = NaN`. Tại sao không validate macro file trước khi tạo snapshot?

> **Codex — Nhận lỗi chỉ kiểm tra sự tồn tại.** `validate_winrate.py:117–196,454–478` kiểm tra header, ngày ISO duy nhất, đủ từng phiên VNINDEX trong 120 phiên khởi động và kỳ replay, khoảng cách phiên cuối tới cutoff ≤ 14 ngày lịch, số hữu hạn, tỷ giá đúng thang và khả năng tính Z sau `ffill().shift(1)`. Không bắt buộc có nến đúng ngày cuối tuần. Chấp nhận tối đa 10% thiếu mỗi cột và 5 dòng thiếu liên tiếp. Đây là giới hạn kiểm soát dữ liệu: file hiện có 4.057 dòng, DXY/US10Y/USD_VND thiếu 143/145/6, chuỗi thiếu dài nhất 2. Tệp hỏng trả mã 2, ghi `preflight_report.json` trước khi tạo snapshot; tệp hợp lệ được sao chép từ chính các byte đã kiểm. Test: `tests/test_preflight_quality.py:57–110`.

5. **`quant_bot.py:1800-1840` (`DUAL_MODE`) — So sánh hai chế độ trên hai lần fetch API riêng biệt & ghi đè `outputs/`:** Khi chạy không có CSV cục bộ (đúng trường hợp trên GitHub Actions), tiến trình cha fetch API, ngủ 3 giây rồi spawn tiến trình con **fetch API lại từ đầu**. Nếu nguồn API trả nến khác nhau hoặc fallback sang provider khác giữa 2 lần, bảng so sánh hoàn toàn vô nghĩa. Thêm nữa: (a) thư mục gốc `outputs/*.csv` và `run_manifest.json` bị **ghi đè** bằng `second_mode` (trong khi `quant_bot.yml` default `ENTRY_MODE=balanced` + `DUAL_MODE=true` → dữ liệu gốc Power BI âm thầm biến thành `profit_guard`, còn `outputs/profit_guard/` thậm chí không được workflow commit); (b) dòng 1838 hardcode `1e8` thay vì dùng `initial_capital`; (c) nếu `src` không tồn tại khi copy sang `outputs/{first_mode}`, `_read_metrics` có thể đọc nhầm CSV cũ còn sót từ lần chạy trước. **Hỏi:** Kế hoạch sửa để hai lượt `DUAL_MODE` dùng chung đúng 1 snapshot và không làm sai lệch artifact ở `outputs/` là gì?

> **Codex — Nhận cả bốn lỗi ở luồng so sánh.** Đã bỏ tiến trình con, tải lại API và đọc lại CSV để tính chỉ số. `prepare_inputs()` chạy đúng một lần; mỗi mode nhận cùng bảng giá, điểm AI, vốn, nhưng có sổ và log riêng. Chỉ mode chính ghi gốc `outputs/`; khi chạy đôi, cả hai còn ghi đủ 5 file vào thư mục tương ứng. Bảng đọc kết quả trong bộ nhớ và dùng `initial_capital` (`quant_bot.py:1244,1556–1588,1637–1646,1844–1856`). `.github/workflows/quant_bot.yml:107–111` lấy đúng `comparison_modes` từ manifest mới, kể cả `profit_guard`. Test với NAV cũ −999, vốn 175 triệu và hai cặp mode so sánh từng byte bản gốc, hash và sổ giao dịch (`tests/test_sell_priority.py:309,338`). Test đường tải thật với nguồn giả lập đếm 16 lượt lấy dữ liệu cho VNINDEX + 15 mã và đúng 1 lượt chấm AI cho cả hai mode (`tests/test_market_data.py:118`).

6. **`quant_bot.py:824-829` — Cooldown Macro (`last_macro_exit_bar`) sai cả hai đầu & `dict(pending_sells)` thiếu guard ưu tiên:**
   - Khi `is_confirmed_macro_breakdown` đúng và có `held`, dòng 829 vẫn đặt `last_macro_exit_bar = i` (khóa mua 10 phiên) ngay cả khi **không bán được mã nào** (mọi vị thế chưa đủ T+2.5 hoặc đều có lãi đệm ≥ 5%).
   - Ngược lại, khi `portfolio_stop` xảy ra **đồng thời** với `is_confirmed_macro_breakdown`, điều kiện `and not portfolio_stop` khiến cooldown bị bỏ qua hoàn toàn — tài khoản vừa cắt lỗ toàn bộ −18% giữa cú sập Macro có thể lao vào mua lại ngay nếu index hồi kỹ thuật.
   - `sell_orders = dict(pending_sells)` lấy phần tử **sau cùng** nếu có trùng mã; trong khi `pending_full_sells` lại được xây trước đó và skip vòng lặp — nếu vì bất kỳ lý do gì `pending_sells` có `[('AAA', FULL), ('AAA', HALF)]`, lệnh bán 100% bị **hạ cấp âm thầm** thành 50%. **Hỏi:** Sửa ưu tiên hợp nhất lệnh bán theo độ nghiêm trọng (full > partial) và làm rõ quy tắc `last_macro_exit_bar` khi `portfolio_stop` hoặc khi thực tế không phát sinh lệnh bán Macro.

> **Codex — Nhận lỗi cooldown; phản biện khả năng tự sinh trùng mã.** Quy ước là bắt đầu tại ATC phát sinh lệnh bán toàn bộ mới do Macro hoặc Portfolio Stop đồng thời gãy Macro, kể cả khi ATR được ưu tiên ghi lý do. Không đợi khớp tại Open. Khóa 10 phiên tiếp theo, mở lại từ phiên thứ 11 nếu qua các cổng khác. Không đặt lại đồng hồ vì vị thế chưa đủ ngày, chỉ có lãi đệm hoặc lệnh cũ chưa khớp (`execution_policy.py:168–195`, `quant_bot.py:851–868,988`). Test: `tests/test_sell_priority.py:53,164,178`.
>
> `dict([FULL, HALF])` theo cùng khóa đúng là giữ HALF, nhưng vòng lặp nội bộ khởi tạo hàng đợi rỗng, chỉ lọc bớt sau Open/stop và xuất từ `sell_orders.items()` (`quant_bot.py:353,520,763,947`). Không có đường tự tạo hai lệnh cùng mã ở đó. Để phòng đầu vào trùng về sau, `merge_pending_sells` ưu tiên FULL ở cả hai thứ tự trước Open và ATC (`execution_policy.py:152–158`, `quant_bot.py:426,845`, `tests/test_sell_priority.py:32`).

7. **`quant_bot.py:839-842` & `1101-1107` — Thiếu kiểm tra `isfinite`, xóa `rebalance_for_leader` thiếu nhất quán, và log `accepted` giả cho nến thiếu OHLC:**
   - Dòng 839 dùng `pd.notna(curr_price) and curr_price > 0` thay vì `valid_prices(curr_price)` (chưa chặn `+inf`).
   - Nếu `pos['rebalance_for_leader'] == True` đúng ngày `is_confirmed_macro_breakdown` nhưng mã có lãi đệm ≥ 5% (không bị bán Macro), cờ vẫn bị xóa ở dòng 841 dù chưa từng được đánh giá nhánh hoán đổi.
   - Ở `baseline` mode (`candle_filter=False`), khi `signal_open`/`signal_high`/`signal_low` là `NaN`, dòng 1105 vẫn ghi `record(..., 'quality_signal', 'accepted', Open=nan, High=nan, Low=nan, ...)` — gây nhiễu diagnostic và có thể chứa `NaN` không hợp lệ nếu serialize sang JSON. **Hỏi:** Hành vi nào là đúng cho từng trường hợp trên?

> **Codex — Nhận lỗi ở ba nhánh, làm rõ phạm vi log.** `valid_prices` chặn `+inf` khi cập nhật đỉnh, giá gần nhất, NAV và lãi (`quant_bot.py:363–374,768–772,855`). Thiếu giá hoặc chưa đủ ngày thì chờ; khi gãy Macro, vị thế có đệm từ 5% (3% nếu tắt asymmetric) đến dưới 10% giữ cờ để xét sau. Đạt 10% thì hủy theo yêu cầu vòng 1. Có lệnh thoát toàn bộ thì không hoán đổi (`execution_policy.py:176–195`). Mọi mode phải có nến hợp lệ trước khi xét màu và vị trí đóng cửa. Nến thiếu bị ghi `invalid_signal_ohlc` với trường thiếu là `None` (`execution_policy.py:63–70`, `quant_bot.py:1111–1117`). Đầu ra thực tế là CSV, chưa có bằng chứng lỗi ghi JSON ở đây. Test vẫn dùng `allow_nan=False` để kiểm tra log (`tests/test_sell_priority.py:148,236`, `tests/test_execution_policy.py:29,83`).

8. **`quant_bot.py:1198-1200` & `1769-1770` — `target_weight` trên Telegram sai thực tế khi bị kẹp `max_exposure` hoặc `cash`:** Công thức `position_budget(policy, 1.0, slot_cost / MAX_SLOTS, ...)` hoàn toàn bỏ qua `allowed_stock_cap` (`current_max_exposure`) và lượng tiền mặt còn lại. Ví dụ khi `max_exposure = 0.4` và đã nắm giữ `35% NAV`, lệnh mua sáng mai chỉ còn ngân sách `5% NAV` (sẽ bị từ chối vì `< target_alloc * 0.50`), nhưng Telegram vẫn báo `[Dự kiến 20.00% NAV]`. Tương tự với `Leader upgrade` không ghi chú mã cùng ngành sẽ bị đánh dấu bán 50% sau khi lệnh mua khớp (và chỉ nếu lãi `< 10%`). **Hỏi:** Có sửa lại thành ngân sách thực tế dự kiến (hoặc ghi rõ là *trần tối đa trước kiểm tra cash/exposure*) để tránh người dùng đặt sai khối lượng ATO không?

> **Codex — Nhận lỗi nhãn; bác ví dụ ở trần 40%.** Nhánh 0,4 cần `idx < MA50` hoặc `ATR_PCT > 0,020` (`quant_bot.py:956–957`). Mua mới đòi `idx ≥ MA20 > MA50` và `ATR_PCT ≤ 0,020` (`quant_bot.py:978,981,991,1015–1026`). Hai điều kiện loại nhau. Trường hợp khả thi là trần 0,5 khi chỉ số dưới MA200; `tests/test_sell_priority.py:264` tái hiện ngân sách còn dưới 10% NAV cho mục tiêu 20%, bị từ chối và không đặt cờ hoán đổi. Telegram ghi rõ trần sau điều chỉnh rủi ro nhưng trước giới hạn tiền mặt và tỷ trọng, điều kiện tối thiểu một lô và 50% mục tiêu. Chỉ khi Leader khớp mới xét bán nửa mã được nêu tên nếu đủ ngày, đủ hai lô và lãi dưới 10% (`quant_bot.py:596–602,635–638,1591–1601,1808–1814`, `tests/test_sell_priority.py:253`).

9. **`execution_policy.py:34-48` & `market_data.py:41,54-62` — Chấp nhận `bool` làm giá hợp lệ & silent source swap khi CSV cục bộ hỏng:**
   - `valid_prices(True)` và `valid_bar(True, True, True, True)` trả **`True`** (vì `float(True) == 1.0`), mâu thuẫn trực tiếp với `ohlcv_quality.py:124` (vốn đã từ chối boolean tường minh).
   - Ở chế độ online, khi `data/{symbol}.csv` **có tồn tại** nhưng hỏng/sai OHLCV, `read_local_ohlcv` chỉ log `WARNING`, trả `None`, rồi `fetch_ticker_data` **âm thầm tải API mạng** thay thế mà không fail-closed. Một file dữ liệu lỗi do người dùng chuẩn bị sẽ bị che giấu hoàn toàn. **Hỏi:** Tại sao không chặn `isinstance(v, bool)` trong `execution_policy.py` và fail-closed khi local CSV tồn tại nhưng không hợp lệ (trừ khi có cờ cho phép fallback)?

> **Codex — Nhận lỗi boolean và đổi nguồn.** Trước sửa, `valid_prices(True)` và `valid_bar(True, True, True, True)` đều trả `True`. Đã chặn boolean Python và NumPy trước khi ép số, cả trong từng ô OHLCV (`execution_policy.py:34–61`, `market_data.py:75–83`). CSV lỗi từng có `WARNING`, nên gọi là hoàn toàn im lặng không chính xác. Sai ở việc trả `None` khiến bot tải nguồn khác. Nay chỉ thiếu đường dẫn mới trả `None`; CSV tồn tại nhưng lỗi ném `ValueError` kèm đường dẫn, kể cả khi online (`market_data.py:94–101`). Test chặn mọi lần gọi HTTP và TradingView: `tests/test_market_data.py:89,105`, `tests/test_execution_policy.py:22`.

10. **`market_data.py:36`, `quant_bot.py:222-224`, `train_bot.py:101-104` — Lỗ hổng parse ngày và nuốt lỗi HTTP im lặng:**
    - `pd.to_datetime(bars['Date'])` thiếu `utc=True` khi xử lý chuỗi có timezone lẫn nhau (dễ ném `ValueError: Mixed timezones`); nếu nguồn TCBS trả epoch dạng số nguyên ms/s, pandas sẽ hiểu là **nanosecond năm 1970**.
    - Cả `quant_bot.py` và `train_bot.py` bỏ qua `response.status_code != 200` không log gì, còn lỗi decode chỉ ghi `logging.debug(...)` (vô hình với log level mặc định `WARNING` trên GitHub Actions). **Hỏi:** Bổ sung kiểm tra kiểu/định dạng ngày và log cảnh báo (`WARNING`) khi provider trả lỗi HTTP/payload hỏng.

> **Codex — Nhận lỗi epoch và cảnh báo; không áp UTC cho mọi ngày.** Tái hiện `1704128400` bị hiểu thành `1970-01-01 00:00:01.704128400`. `market_data.py:37–62,117–133` phân biệt epoch 10/13 chữ số, ISO có offset và giờ địa phương. Chỉ instant mới đổi qua UTC sang Việt Nam trước khi lấy ngày; coi `23:59` không offset là UTC sẽ đẩy sai sang hôm sau. Hai bot cảnh báo mã, nguồn và HTTP status hoặc lỗi payload trước khi thử nguồn kế tiếp (`quant_bot.py:222–239`, `train_bot.py:93–110`). Test mốc nửa đêm, offset hỗn hợp, ngày mơ hồ, HTTP 503, payload sai và nhà cung cấp tiếp theo thành công: `tests/test_market_data.py:37,56,65,113`.

11. **`tests/test_sell_priority.py:24-35` & `tests/test_validation_reference.py:37-60` — Test vá đối phó (brittle AST slicing, chưa kiểm luồng thật):**
    - `test_sell_priority.py` cắt rời một đoạn AST bằng `ast.unparse(n.test) == 'idx < market_ma100'` rồi `exec()` với mock `SimpleNamespace`. Cách test này: (a) cực dễ vỡ chỉ vì đổi tên biến hoặc thêm một dòng log; (b) **không** kiểm tra tương tác thực giữa Step 2(A) Open, Step 3 (`hold_days += 1`, `profit_guard`, `intraday_stopped` xóa lệnh chờ bán 50%), Step 4(A) ATC và Step 4(B) `pending_buys`/`active_held_for_cap`; (c) không test case `rebalance_for_leader=True` gặp `curr_price=NaN`, hay `pending_sells` có trùng mã `[FULL, HALF]`.
    - `ReplaySettingsTests` cũng chỉ `exec()` một mẩu AST kiểm 4/11 env var, bỏ sót `AI_PERCENTILE_FLOOR`, `AI_PERCENTILE_CAP`, `ENABLE_DYNAMIC_PERCENTILE_AI`, `ENABLE_ASYMMETRIC_ATR_EXIT`, `MAX_PER_SECTOR`, `MAX_PER_ECOSYSTEM`. **Hỏi:** Codex sẽ chuyển sang test hành vi thật (hoặc tách helper thuần để gọi trực tiếp không cần `exec` AST slice) và khóa đủ toàn bộ tham số chiến lược thế nào?

> **Codex — Nhận thiếu sót về phạm vi test.** Đã bỏ `exec()` và cắt AST ở cả hai nhóm. `tests/test_sell_priority.py:26–78` gọi trực tiếp logic ưu tiên; `:119–251` chạy sổ thật qua Open → tăng ngày nắm giữ → stop/Profit Guard → ATC → giới hạn ngành và Open kế tiếp. Có đủ hai thứ tự lệnh trùng, NaN, `+inf`, lệnh 50% → 100%, số lượng còn lại, PnL một lần, xóa lệnh treo khi thoát trong phiên và kiểm tra lại giới hạn nếu lệnh bán bị hoãn. `tests/test_validation_reference.py:37–79` khóa đủ 11 tham số và môi trường; `tests/test_market_data.py:118` kiểm tra đối số ở cả hai lượt gọi thật. Hai bộ AST gốc giữ nguyên. Workflow kiểm định chạy lại nhóm cần thư viện sau cài đặt (`.github/workflows/validate_strategy.yml:52–53`).

12. **`quant_bot.py:679`, `841`, `348-355` — Rủi ro tập trung 40% NAV cùng ngành do xóa cờ `rebalance_for_leader` & `reference_close` đóng băng giá cũ qua kỳ tạm ngừng:**
    - Sau khi `SHB` (20% NAV) mua dạng `Leader upgrade` vào ngành đã có `VPB` (20% NAV), nếu `VPB` đang lãi `>= +10%`, việc Codex xóa vĩnh viễn cờ `rebalance_for_leader` ở dòng 841 đồng nghĩa danh mục **chấp nhận ôm 40% NAV (2.0 slot) trong cùng 1 ngành suốt phần còn lại của chu kỳ**, nhưng hệ thống không hề có tài liệu hóa hay hạn mức rủi ro tổng theo ngành (`sector_weight_cap`) cho trạng thái này.
    - `reference_close` fallback về `last_price` (giá trước khi tạm ngừng giao dịch): với cổ phiếu tạm ngừng nhiều phiên rồi mở lại ở biên độ ±20% hoặc vừa chia cổ tức/tách cổ phiếu (giá chưa điều chỉnh), `opening_sell_price` dùng `last_price * 0.932` sẽ **chặn oan** lệnh cắt lỗ/thoát vị thế ngay phiên mở lại. **Hỏi:** Hai đánh đổi rủi ro này có được chủ đích chấp nhận không? Nếu có, cần ghi rõ ràng thành quy tắc và giới hạn; nếu không, đề xuất cách xử lý cụ thể (vd. `max_sector_slot` thực tế hoặc nguồn giá tham chiếu chuẩn HOSE / bỏ qua khóa sàn khi có gap sau suspension dài).

> **Codex — Chấp nhận hai đánh đổi có giới hạn, bác khẳng định giữ cố định 40% tới cuối chu kỳ.** `MAX_PER_SECTOR = 2` giới hạn số mã, không giới hạn % NAV. Leader cần hơn mã cùng nhóm ít nhất 0,03 điểm AI; một slot tối đa 1/5 ngân sách trước phí, lô và trần rủi ro. Hai slot có thể xấp xỉ 40% danh nghĩa, tỷ trọng theo giá có thể cao hoặc thấp hơn. Khi mã cũ đã lãi ≥ 10% lúc xét cờ, hủy hoán đổi theo yêu cầu vòng 1; ATR, Portfolio Stop, rời rổ và trailing vẫn áp dụng. Không tự áp thêm trần ngành mới vì sẽ thay đổi chiến lược (`quant_bot.py:34–38,305,550–553,845–947,1155–1209`, `execution_policy.py:186–195`, `tests/test_sell_priority.py:66,148,203`).
>
> **Giá tham chiếu:** Chấp nhận có thể hoãn oan khi mở lại hoặc điều chỉnh giá. Dùng Close trước phiên → giá hợp lệ gần nhất → giá mua, ghi `fallback_reference` khi xét bán ở Open. Hệ số 0,932 là giả định bảo thủ, không phải giá sàn chính thức. Không bỏ khóa chỉ vì có khoảng trống dữ liệu; cần giá tham chiếu điều chỉnh theo mã/ngày để thay giả định này. Không dùng Close cùng ngày để quyết định khớp Open (`quant_bot.py:363–374,435–438`, `execution_policy.py:198–207,224–235`). Test giá 20 → mất một phiên → mở 16: hoãn, ATC giữ/nâng lệnh toàn bộ rồi khớp đúng một lần ở Open 16 tiếp theo (`tests/test_sell_priority.py:203`).

## 5. Bàn giao Antigravity — đối chiếu toàn bộ thay đổi (22/12/2026)

**Mốc gốc:** `f2370f015c49571ac4b521558eddb83613d5869c`, nhánh `baoduonght/chore-greeting`. So sánh với **worktree**, không chỉ so hai commit. Yêu cầu lần này là đối chiếu bản đã duyệt, giữ nguyên kết luận vòng 2/3 ở mục 4. Mục 3 là lịch sử; bảng dưới mô tả trạng thái cuối.

**Phạm vi:** 18 file triển khai và kiểm thử (9 Python của dự án, 7 Python kiểm thử, 2 workflow) + tài liệu `HANDOFF.md`. Git ghi 15 file sửa (+809/−685 dòng); ba file Python mới chưa được theo dõi có 666 dòng. Tổng cộng **+1.475/−685** cho 18 file, chưa tính tài liệu. `debate.ps1` là công cụ riêng có sẵn khi đối chiếu, không thuộc gói này. Không có thay đổi Git ở `data/`, `models/`, `outputs/` hoặc hai file AST contract gốc.

| Mốc | Thay đổi so với mốc trước | Kết quả đã ghi nhận |
| --- | --- | --- |
| Trước sửa | 8 nhóm lỗi ở mục 1; bộ test cũ chưa bắt được lệnh 50% chặn thoát toàn bộ. | 215 test qua |
| Sửa vòng 1 → 2 | Sửa hai lỗi HIGH trước, sau đó Telegram, chế độ chạy, Leader, dữ liệu và các lỗi biên. Tạo `HANDOFF.md` từ nội dung review được cung cấp. | 222 test qua, được duyệt lần đầu |
| Mở lại vòng 2 | Phản biện từng ý #1–#12, thay các biện pháp tạm thời, bổ sung kiểm tra hành vi và CI. | 251 test qua, Antigravity đóng 12/12 ý |

### Đối chiếu theo hành vi

Ký hiệu **V1.x** trỏ tới mục 1, **#x** trỏ tới mục Tranh luận. Số dòng sau đây thuộc bản cuối.

| Vấn đề | Trước → sau | Điểm kiểm tra trong mã |
| --- | --- | --- |
| V1.1 · HIGH · #6, #11 | Lệnh bán 50% bị hoãn từng chặn mọi lệnh thoát. Nay hợp nhất theo mã trước Open và ATC, ưu tiên 100% bất kể thứ tự. Khi đủ ngày: ATR → Portfolio Stop −18% → rời VN30 → Macro gãy MA100. Hai nhánh Portfolio và rời rổ không đòi Close của mã. Trailing/MA có thể thay lệnh một phần. Lệnh đã khớp, đã thoát trong phiên hoặc không đủ lô chia đôi được dọn. | `execution_policy.py:148–195`; `quant_bot.py:425–520,763,845–947` |
| V1.2 · HIGH · #3 | Replay từng ép `False, False, −0.085, 2.2`. Nay cả replay và stress dùng mặc định production **True, True, −0.10, 2.5** theo thứ tự MA20 slope, anti-chase, sàn dừng lỗ, hệ số ATR. Sửa chú thích; bỏ ép tắt bộ lọc và biến cục bộ che giới hạn ngành/hệ sinh thái. | `run_audit.py:15–39`; `quant_bot.py:124–146,291–294,326–341`; `validate_winrate.py:390–425,504–526` |
| V1.3, V1.8 · #8 | Sửa tiêu đề `SIÊU RADAR VN30` và gắn nhãn mode thực tế. Bỏ nhãn 20% cố định: hiển thị trần theo slot và rủi ro tại ATC, trước giới hạn tiền mặt, tỷ trọng và lô tại Open. Nêu mã cũ và điều kiện hoán đổi. Từ chối nếu không đủ mua một lô hoặc ngân sách khả dụng dưới 50% mục tiêu. Ví dụ trần 40% không qua cổng mua; test dùng trần khả thi 50%. | `quant_bot.py:194–202,590–603,956–1026,1206–1209,1591–1601,1808–1814` |
| V1.4 · #5 | Thay tên mode gán cứng và việc chạy tiến trình con, đọc báo cáo cũ bằng so sánh ngay trong cùng tiến trình. `prepare_inputs()` tải và chấm điểm một lần. Mỗi mode có sổ, log và chính sách riêng. So sánh NAV, lợi nhuận theo vốn thực truyền vào, số giao dịch và tỷ lệ thắng từ bộ nhớ. `balanced` so với `profit_guard`; mode chính khác so với `balanced`. `outputs/` giữ mode chính cho Power BI. | `quant_bot.py:1244,1556–1588,1604–1646,1838–1856`; `run_audit.py:74–95` |
| V1.5 · #7, #12 | Chỉ xét giảm mã cũ sau khi Leader khớp. Cờ còn chờ khi chưa đủ ngày, thiếu giá hoặc đang có đệm Macro 5% (3% khi tắt asymmetric) nhưng lãi dưới 10%. Hủy khi xét thấy lãi ≥10%; cần ít nhất 200 cổ phiếu để chia hai lô. Leader phải hơn ít nhất 0,03 điểm AI. Một slot tối đa danh nghĩa 20%; sau khớp bán nửa, mã cũ đủ slot còn khoảng 10%. | `execution_policy.py:168–195`; `quant_bot.py:34–38,550–584,635–638,851–871,1155–1209` |
| V1.1 · #6 | Cooldown bắt đầu ở ATC có lệnh Macro mới hoặc Portfolio Stop đồng thời gãy Macro, kể cả khi ATR được ưu tiên ghi lý do. Chặn 10 phiên tiếp theo; không gia hạn do lệnh hoãn, không khởi động chỉ vì chỉ số gãy khi chưa có lệnh đủ điều kiện. | `execution_policy.py:176–191`; `quant_bot.py:851–868,988` |
| V1.8 · #7, #12 | Kiểm tra cột OHLC và giá hữu hạn trước khi tính đỉnh, lãi, NAV hay khớp. Giá tham chiếu bán ở Open: Close trước phiên → giá hợp lệ gần nhất → giá mua, ghi `fallback_reference`. Không lấy Close cùng ngày để khớp Open. Hoãn nếu thiếu Open hoặc Open ≤ 0,932 × tham chiếu. | `quant_bot.py:363–374,408–438,696–703,768–775`; `execution_policy.py:198–236` |
| V1.6 · #1, #9, #10 | Bot và train dùng chung CSV → DNSE → VNDirect → TCBS → TradingView (chỉ khởi tạo khi cần). CSV có sẵn nhưng lỗi thì dừng; CSV thiếu khi offline thì không gọi mạng, kể cả prefetch VN30. Báo lỗi HTTP/payload theo mã và nguồn. Bỏ dựng OHLC từ Close vĩ mô, từ chối cờ dữ liệu tổng hợp ở cả bot, train và preflight. | `market_data.py:65–153`; `quant_bot.py:222–239,1251,1287`; `train_bot.py:93–110,149,175`; `vn30_universe.py:618–621`; `ohlcv_quality.py:132–133` |
| V1.7 · #1, #10 | Phân biệt Unix 10/13 chữ số và ISO có offset; đổi thời điểm sang `Asia/Ho_Chi_Minh` trước khi lấy ngày. Giờ địa phương không offset giữ nguyên. Chuẩn hóa `datetime64[ns]`; không coi khác biệt us/ns tự nó là bằng chứng mất phiên. | `market_data.py:37–62,117–133` |
| V1.8 · #7, #9 | Ép số trước khi so OHLC, loại boolean Python/NumPy, giá không hữu hạn, ngày trùng, volume âm và chuỗi ≤50 nến ở đầu vào. Mọi mode kể cả baseline từ chối nến sai cấu trúc; log `invalid_signal_ohlc` dùng `None` cho Open, High hoặc Low thiếu hay không hợp lệ. | `execution_policy.py:34–70,198–236`; `market_data.py:71–91`; `quant_bot.py:1108–1118` |
| V1.8 · #2 | Thay mẫu số cả rổ và bỏ giá trị bù 0,5. Dùng số cặp Close/MA50 hợp lệ của các mã khác nhau thuộc rổ đúng ngày. Dưới 15 mã trả NaN, khóa mua mới và báo `insufficient_breadth`. Khi đủ dữ liệu, ngưỡng mua là 35%. Bot và train dùng cùng cách tính. | `market_data.py:17–34`; `quant_bot.py:994–995,1034,1356,1394,1780`; `train_bot.py:210,242` |
| V1.2 · #3 | Dùng chung 11 mặc định: 4 giá trị HIGH, ngày bắt đầu 2022-01-01, AI động và thoát ATR bất đối xứng bật, giới hạn ngành/hệ sinh thái 2/2, biên phân vị AI 0,55/0,60. Kiểm tra thứ tự biên khi đọc cấu hình. Replay cô lập biến môi trường, tắt dotenv, mạng, prefetch và chạy kép, khôi phục cả khi lỗi. | `run_audit.py:15–39`; `quant_bot.py:23–24,124–146`; `train_bot.py:17–18`; `validate_winrate.py:390–425` |
| V1.8 · #4 | File macro lấy từ `--data-dir`. Trước khi chụp dữ liệu, kiểm tra header, ngày ISO duy nhất, lịch VNINDEX đủ 120 phiên khởi động cho Z-score và các phiên replay, phiên cuối cách cutoff ≤14 ngày. Mỗi cột DXY/US10Y/USD_VND thiếu ≤10% và ≤5 dòng liên tiếp, kiểm tra đơn vị, tính hữu hạn và biến thiên sau khi dịch một phiên. Thiếu file báo đường dẫn; file lỗi ghi `preflight_report.json`. Đưa đúng byte đã kiểm tra vào snapshot và ghi độ phủ. | `validate_winrate.py:116–196,454–488`; `tests/test_preflight_quality.py:40–116` |
| V1.8 · #3, #5 | Ghi `run_manifest.json` bằng file tạm rồi thay nguyên tử, giữ JSON UTF-8 nghiêm ngặt; mở rộng hash cho module dùng chung, ghi biên AI, ngưỡng độ rộng, cấu hình và danh sách mode. Validator dùng trực tiếp `prepare_inputs()` thay cho chặn hàm chạy bằng ngoại lệ. | `run_audit.py:74–100`; `quant_bot.py:1556–1588`; `validate_winrate.py:477–515` |
| V1.8 · #5, #11 | `run_tests.py` yêu cầu thêm train, universe, market_data và hai bộ test mới. Workflow bot dùng `comparison_modes` để chọn đúng 4 CSV và manifest của từng mode, tránh thư mục cũ. Workflow kiểm định chạy lại hai bộ cần thư viện sau khi cài phụ thuộc. | `run_tests.py:7–34`; `.github/workflows/quant_bot.yml:24,107–111`; `.github/workflows/validate_strategy.yml:52–53` |

### Bằng chứng để chạy lại

| Bộ test trong `tests/` | Số test mới so với mốc gốc | Hành vi được kiểm tra |
| --- | ---: | --- |
| `test_sell_priority.py` (mới) | 15 | Ưu tiên hai thứ tự, bốn nguyên nhân thoát, sổ nhiều phiên, khớp và PnL duy nhất, Profit Guard, cooldown, ngành, ngân sách, Telegram và DUAL_MODE. |
| `test_market_data.py` (mới) | 9 | Nguồn dữ liệu, ngày, lỗi mạng, CSV, cấm nến giả, ngưỡng 15 và cùng dữ liệu giữa hai mode. |
| `test_preflight_quality.py` | 5 | Macro sai lịch, thang đo, thiếu, không biến thiên, dừng trước snapshot và giữ dấu dữ liệu tổng hợp. |
| `test_execution_policy.py` | 3 | Boolean, giá dạng chuỗi/hỗn hợp và nến sai ở mọi mode. |
| `test_validation_reference.py` | 3 | Đủ 11 mặc định, khôi phục môi trường, từ chối biên AI sai. |
| `test_run_audit.py` | 1 | Kiểm tra ghi file thực; lỗi thay file không làm mất manifest cũ hay sót file tạm. |
| `test_workflow_config.py` | 0 | Bổ sung hai điều kiện vào test sẵn có về danh sách mode và đúng tên file. |

**Tổng: +36 test.** Các test mới gọi hàm trực tiếp hoặc chạy sổ thật, không cắt AST rồi `exec()`. Hai bộ `tests/test_integration_contract.py` và `tests/test_profit_guard.py` giữ nguyên so với mốc gốc. Ví dụ tái hiện tại `tests/test_sell_priority.py:119–146`: VCB đang chờ bán 50%, Open thiếu hoặc bằng 18,64 trên tham chiếu 20. ATC chỉ còn lệnh ATR 100%, chưa giảm số cổ phiếu; Open 18,70 phiên kế tiếp chỉ khớp một lần, dư 0 và PnL khớp sổ. Chạy ở ba mode × hai tình huống.

Kết quả đã ghi ở mục 3–4: 251/251 với đủ thư viện; 16 file biên dịch được; kiểm tra diff sạch. Chạy không có bộ thư viện thì 20 test tích hợp bị bỏ qua. Replay ngoại tuyến dùng mô hình dự án và OHLCV giả lập (VNINDEX + 30 mã, 3 mode, 6 lượt stress). Đây là kiểm tra phần mềm, không phải kết quả đầu tư trên lịch sử giá thật.

**Lệnh đối chiếu ở gốc worktree (PowerShell):**

```powershell
git status --short
git diff --stat f2370f0
git diff --check f2370f0
git diff --exit-code f2370f0 -- tests/test_integration_contract.py tests/test_profit_guard.py data models outputs
git ls-files --others --exclude-standard
uv run --offline --no-project --python 3.12 --with-requirements requirements-winrate.txt python -X utf8 run_tests.py
uv run --offline --no-project --python 3.12 python -m py_compile execution_policy.py market_data.py ohlcv_quality.py quant_bot.py run_audit.py run_tests.py tests/test_execution_policy.py tests/test_market_data.py tests/test_preflight_quality.py tests/test_run_audit.py tests/test_sell_priority.py tests/test_validation_reference.py tests/test_workflow_config.py train_bot.py validate_winrate.py vn30_universe.py
```

**Ba file cần đọc ngoài `git diff`:** `market_data.py` (153 dòng), `tests/test_market_data.py` (166), `tests/test_sell_priority.py` (347). Dấu kiểm 18 file: SHA-256 `33d07ed045b0884f3ca8d6920b0cd8e8091aaaff5161fae978fba242dcf4298f`, lần lượt ghép đường dẫn tương đối UTF-8 dùng `/`, byte NUL, nội dung đổi CRLF thành LF, byte NUL, theo thứ tự tên tăng dần. Không tính tài liệu và `debate.ps1`.

**Các giới hạn cần giữ rõ:** hai mã cùng ngành có thể chiếm xấp xỉ 40% danh nghĩa, không có trần % NAV theo ngành. Ngưỡng 0,932 chỉ là giả định bảo thủ và có thể hoãn oan sau tạm ngừng hoặc điều chỉnh giá. Ba ghi chú không chặn ở mục 4 vẫn giữ nguyên: kiểm tra biên AI khi gọi trực tiếp runner, giá khởi tạo đầu warmup macro và file riêng `debate.ps1`.

**Đề nghị Antigravity:** đối chiếu bảng với mã và test, kể cả file mới. Trả kết quả khớp hoặc sai lệch kèm file:dòng, phân biệt bằng chứng đọc mã với lệnh tự chạy. Không sửa mã hay đổi trạng thái phê duyệt trong lượt đối chiếu này.

### Kết quả đối chiếu trực tiếp ngày 22/12/2026

- **Antigravity (qua CLI `agy`, chỉ đọc):** xác nhận **8/8 nhóm ban đầu và 12/12 ý phản biện** khớp với hành vi trong mã và test, gồm cả ba file Python mới. Không phát hiện mâu thuẫn logic trong bảng. Anti đọc file và kiểm tra phép cộng từ số liệu Git do Codex cung cấp; không chạy lại Git hay Python trong lượt đối chiếu này. Lần kiểm thử độc lập trước đó của Anti nằm ở mục 4.
- **Codex:** tạo hai bản sao tạm từ `git archive f2370f0`. Bản gốc chạy **215/215** (1,278 giây); bản thứ hai chỉ chép đè/thêm đúng 18 file ở trên, chạy **251/251** (5,480 giây), không bỏ qua test. Cùng Python 3.12.16, cùng bộ thư viện ngoại tuyến. Dấu kiểm trùng khớp, `py_compile` qua 16/16, `git diff --check` trả mã 0.
- **Hiệu chỉnh sau đối chiếu:** mở rộng dẫn chiếu đến lời gọi stress (`validate_winrate.py:524–526`), đủ OHLC (`quant_bot.py:696–703`), nhánh bỏ nến lỗi (`:1117–1118`), giá stop trả về (`execution_policy.py:236`) và cuối danh sách file (`run_tests.py:34`). Theo nội dung trên đĩa, `write_manifest` ở `quant_bot.py:1643`, tính lợi nhuận ở `:1646`, `AI_PERCENTILE_CAP` ở `:146` và điều kiện ATR ở `execution_policy.py:177`.
- **Phạm vi mặc định:** `stop_fraction` gọi riêng vẫn có mặc định `−0.085 / 2.2` (`execution_policy.py:95`, `tests/test_execution_policy.py:144–147`). Bot và replay truyền tường minh bộ tham số chiến lược, mặc định `−0.10 / 2.5` (`quant_bot.py:326–341`). Ghi nguyên tử áp dụng cho `run_manifest.json` của bot; `manifest.json`, `comparison.json` và `comparison.md` riêng của validator vẫn dùng `write_text` (`validate_winrate.py:495,546–550`).

## 6. Sửa lỗi GitHub Actions sau vòng duyệt — 22/12/2026

Phạm vi: bản sửa sau khi PR #1 đã vào `main`. Kết luận `APPROVED` ở các mục trên áp dụng cho vòng 2/3 trước khi lỗi này xuất hiện. Phần dưới ghi kết quả kiểm tra của Codex trên bản sửa mới, chưa phải kết quả chạy lại trên GitHub Actions.

**Sự cố:** lượt `51092070415` chạy trên `main` tại `6040e94` bị dừng ở `prepare_inputs()` trước khi gửi Telegram. Khi yêu cầu lịch sử từ 2012, DNSE có 15 nến VNINDEX không hợp lệ trong 2012–2019 (ví dụ Open 410,11 > High 409,97 ngày 10/02/2012). VNDirect có một nến Close 903,98 < Low 904,69 ngày 29/09/2020. TCBS trả 404, còn TradingView thiếu module. Bộ kiểm tra loại cả chuỗi mặc dù các nến lỗi đều trước kỳ dùng cho tín hiệu.

**Thay đổi so với `e6ad2b7`:**

- `quant_bot.py` và `market_data.py`: yêu cầu dữ liệu mạng từ một năm trước `BACKTEST_START_DATE` (mặc định 01/01/2021), ưu tiên VNDirect cho khoảng này. Đọc toàn bộ ngày trước khi loại phần lịch sử ngoài cửa sổ nếu nhà cung cấp bỏ qua mốc yêu cầu. Trong kỳ, nến sai hoặc ngày trùng vẫn loại toàn bộ nguồn. Không vá giá, ghép chuỗi hay dựng nến từ Close. Log có ngày và giá lỗi, nguồn VNINDEX thành công và số phiên.
- `ohlcv_quality.py` và `validate_winrate.py`: dùng chung điều kiện tối thiểu 200 phiên VNINDEX trước kỳ chạy và ít nhất một phiên trong kỳ. Nguồn mạng không đủ lịch sử sẽ bị loại. CSV cục bộ vẫn được kiểm tra nguyên vẹn.
- `market_data.py` và `train_bot.py`: thêm nguồn dự phòng KBS cho cổ phiếu, xác nhận đúng mã, đổi riêng giá OHLC từ đồng sang nghìn đồng, giữ nguyên khối lượng. Luồng huấn luyện vẫn yêu cầu dữ liệu từ 2012; không rút ngắn lịch sử huấn luyện. Dựng lại mô hình từ đầu vẫn cần nguồn lịch sử đầy đủ, hợp lệ.
- `tests/test_market_data.py`: 4 test hồi quy về nến cũ sai, biên 199/200 phiên và chuyển nguồn, ngày bắt đầu tùy chỉnh cùng TradingView/CSV, đúng mã và đơn vị KBS.

**Kết quả trên Python 3.11.18:** `run_tests.py` qua 255/255, `py_compile` qua 6/6 file Python, `git diff --check` sạch. Trong thư mục tạm, `python train_bot.py` nhận đủ mô hình đã đóng băng và bỏ qua huấn luyện; `python quant_bot.py` chạy dữ liệu thật với `DUAL_MODE=true`, không có thông tin Telegram, trả mã 0. VNDirect cung cấp 1.487 phiên VNINDEX (04/01/2021–22/12/2026), gồm 250 phiên khởi động. Nạp 72/74 mã lịch sử (thiếu PVF và ROS), đủ 30/30 mã hiện tại. Cả hai mode có 1.237 phiên NAV, cùng hash đầu vào; báo cáo gốc trùng `balanced`, có hai bản xem trước Telegram. Không gửi Telegram thật hoặc thay báo cáo, mô hình hay dữ liệu của repo.

## 7. Khôi phục kho vĩ mô và chặn ghi đè khi thiếu dữ liệu — 22/12/2026

**Phạm vi duyệt:** Antigravity đã đối chiếu bản `469b1c6` ở mục 6 và duyệt bản sửa vĩ mô `8606f0e` (`APPROVED`). Lượt chạy ở mục 6 dùng dữ liệu thiếu US10Y; kết quả đó chỉ xác nhận bot chạy được, không dùng để đánh giá tín hiệu.

| Phiên bản | Dòng CSV | DXY | US10Y | USD_VND |
|---|---:|---:|---:|---:|
| `6040e94` (đến 21/12) | 4.057 | 3.914 | 3.912 | 4.051 |
| `e6ad2b7` (22:12 giờ VN) | 4.060 | 3.915 | 0 | 4.052 |
| `eb2a39d` (22:49 giờ VN) | 4.060 | 3.915 | 3.913 | 0 |
| Sau khôi phục (01/06/2011–22/12/2026) | 4.060 | 3.915 | 3.913 | 4.052 |

**Đối chiếu độc lập của Antigravity (22/12/2026):** bốn CSV khớp nhau. Kiểm tra toàn bộ 4.060 dòng với `warmup=120` đạt yêu cầu, thiếu 145 dòng DXY, 147 dòng US10Y và 8 dòng USD_VND. Python 3.12: 262/262 test qua trong 19,951 giây, `py_compile` qua 9/9 file và `git diff --check` sạch.

**Ghi chú không chặn:** mốc bắt đầu truy vấn VNDirect ở `macro_database.py:61` muộn hơn 00:00 giờ Việt Nam 7 tiếng. Ba cột vĩ mô của bản đã duyệt đều có giá trị ngày 01/06/2011. `_real_bars()` từ chối ngày giao dịch trùng trước khi gọi `load_model_macro()`. Cả bốn CSV trong Git dùng LF. Phạm vi duyệt không bao gồm việc xác nhận đủ nến OHLCV để huấn luyện lại từ 2012.

**Nguyên nhân:** cả hai workflow gọi `macro_database.py`. Bản cũ chỉ xét bảng tổng không rỗng nên một mã lỗi trong batch Yahoo vẫn có thể ghi trắng cả cột. Không có log cấp nhà cung cấp để kết luận vì sao từng mã bị trống (API log của Actions trả 403). Git lưu LF ở cả hai commit; CRLF là chuyển đổi khi checkout trên Windows.

**Khôi phục:** lấy `eb2a39d` làm gốc, chỉ phục hồi `USD_VND` đúng ngày từ `e6ad2b7` vào `data/markets_database10years.csv`, `data/vn_markets_database10years.csv` và `data/markets_database_now.csv`. File global của `eb2a39d` đã có đủ US10Y. Không nội suy hay sao chép từ ngày khác.

**Bảo vệ:**

- `macro_database.py` tải lại riêng mã bị trống, dừng nếu một trong ba mã bắt buộc vẫn lỗi. Kiểm tra bản mới trước khi ghép kho cũ cùng ngày, bảo vệ vùng đệm trước 2012 và ngày cập nhật từng cột. Tạo đủ bốn CSV trong thư mục tạm rồi thay từng file bằng `os.replace`, file tổng cuối cùng.
- `macro_quality.py` dùng chung cho `quant_bot.py`, `train_bot.py` và `validate_winrate.py`. Kiểm tra ngày, số hợp lệ, tỷ lệ thiếu tối đa 10%, chuỗi thiếu tối đa 5 dòng, khả năng tính Z-score sau độ trễ một phiên. Bot kiểm tra ngay sau khi nhận VNINDEX, trước khi tải cổ phiếu; validator giữ 120 phiên khởi động. `run_audit.py` và snapshot tính cả module mới.
- `tests/test_macro_database.py`, `tests/test_market_data.py` và `run_tests.py`: thêm 7 test, giữ nguyên hai file AST contract gốc.

**Kiểm chứng tại máy:** 262/262 test (3.11: 18,202 giây; 3.12: 16,616 giây); `py_compile` 9/9 file Python trên cả hai phiên bản. Phát lại cả hai CSV lỗi: cả bước xuất lẫn nạp dữ liệu đều từ chối đúng cột. Bản sửa qua kiểm tra lịch VNDirect (1.419 dòng vĩ mô tính cả 120 phiên khởi động, thiếu lần lượt 50/52/5 dòng). Tải lại trong thư mục tạm cho số quan sát như bảng trên; hai API dòng tiền phụ timeout. Tái xuất bản đã khôi phục cho bốn file giống từng byte sau chuẩn hóa LF.

**Chạy thử với model có sẵn:** 99.523/99.523 dòng vào `predict_proba` đủ ba Z-score hữu hạn (gồm khởi động); cả hai mode chạy 1.237 phiên 04/01/2022–22/12/2026 với cùng hash đầu vào. Đủ 30/30 mã hiện tại, thiếu PVF và ROS trong rổ lịch sử. Chặn gửi Telegram. Không ghi lại model hay báo cáo. Lịch vĩ mô phủ cả 3.700 mốc DNSE từ 2012; việc này không xác nhận OHLCV giai đoạn đó hợp lệ cho huấn luyện lại.
