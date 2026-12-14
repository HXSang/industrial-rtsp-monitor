# Cấu hình ứng dụng

Dành cho người vận hành và kỹ thuật viên triển khai hệ thống.

Tất cả file dùng **JSON chuẩn**, UTF-8: không có comment `//`, không có dấu phẩy sau phần tử cuối. Giải thích trường đặt trong tài liệu này thay vì thêm khóa `_comment` vào dữ liệu.

## Phân nhóm

| File | Nội dung | Thời điểm áp dụng |
|---|---|---|
| `cameras/monitor.json` | `sources`: tên nguồn → URL; `panes`: 8 tên nguồn ứng với 8 ô | Khi START camera |
| `models/registry.json` | Danh sách và model đang chọn; giữ cấu trúc file mẫu hiện có | Khi nạp model |
| `models/runtime.json` | Confidence, ROI, vùng loại trừ và thiết lập từng camera | Giao diện đọc khi mở app; lưu bằng giao diện |
| `plc.json` | Thông số kết nối SLMP riêng tại máy | Khởi động lại app |
| `plc.json.example` | Giá trị PLC mặc định và mẫu không chứa thông tin xác thực | Dùng khi không có `plc.json`; file thật ghi đè các trường |
| `monitoring.json` | Giám sát dữ liệu camera/AI | Khởi động lại app |
| `display.json` | Preview, timer giao diện và số dòng log | Khởi động lại app |

Giữ vị trí `models/runtime.json` để tương thích các cấu hình ROI/camera đã lưu. Không sửa file runtime bằng tay trong lúc app đang chạy vì giao diện có thể lưu đè.

## PLC — `plc.json`

Sao chép `plc.json.example` thành `plc.json` nếu cần cấu hình riêng. Khi không có file thật, mặc định **không gửi PLC** (`enabled=false`).

| Trường | Ý nghĩa |
|---|---|
| `enabled` | `true`: cho phép gửi SLMP; `false`: chỉ tính trạng thái trong phần mềm |
| `host`, `port` | IP/tên máy và cổng SLMP server của PLC |
| `network`, `pc`, `io_module`, `station` | Các trường định tuyến SLMP; phải khớp cấu hình PLC |
| `device`, `address` | Vùng nhớ và địa chỉ đầu; `D` + `100` là D100 |
| `watchdog_ms` | Chu kỳ gửi lại word, đơn vị ms; 0 tắt gửi định kỳ. Trạng thái thay đổi vẫn yêu cầu gửi. Đây không phải heartbeat chứng minh AI còn hoạt động |
| `timeout_s` | Timeout socket, đơn vị giây; không phải giới hạn tổng thời gian từ camera tới PLC |

Một word dùng bit 0–7 cho 8 vùng: 1 yêu cầu DỪNG, 0 cho phép chạy theo quy ước hiện tại. Ghi thành công không chứng minh máy vật lý đã dừng. PLC cần logic xử lý mất kết nối/PC mất điện riêng.

## Giám sát — `monitoring.json`

| Trường | Mặc định | Ý nghĩa |
|---|---:|---|
| `freshness_timeout_s` | 1.0 | Tuổi tối đa của dữ liệu hợp lệ từng vùng, tính từ timestamp publish sau decode. Quá hạn yêu cầu DỪNG, trừ BYPASS có chủ ý |
| `health_check_interval_ms` | 50 | Chu kỳ kiểm tra độc lập với Qt, đơn vị ms |

Cả hai phải dương và hữu hạn; chu kỳ kiểm tra phải là số nguyên. Đây là thông số phần mềm, không phải thời gian đáp ứng an toàn đã xác nhận tại máy.

Tương thích cũ: nếu `plc.json` còn `freshness_timeout_s`, giá trị cũ được ưu tiên để không âm thầm đổi hành vi. Sau khi chuyển cùng giá trị sang `monitoring.json`, xóa trường đó khỏi `plc.json` để chỉ quản lý ở một nơi.

## Hiển thị — `display.json`

| Trường | Mặc định | Ý nghĩa |
|---|---:|---|
| `refresh_interval_ms` | 16 | Chu kỳ timer monitor và editor, không phải FPS detect. Lịch detect chạy trong backend độc lập với timer Qt |
| `preview_max_width` | 960 | Giới hạn chiều rộng preview, pixel |
| `preview_max_height` | 960 | Giới hạn chiều cao preview, pixel; giữ tỷ lệ ảnh |
| `log_max_lines` | 20 | Số dòng gần nhất cho mỗi khung log UI; không giới hạn log file |

Các trường phải là số nguyên dương. Các kích thước này áp dụng nhánh Qt; preview GPU của chế độ thử nghiệm file vẫn có giới hạn riêng, không thay đổi trong lần gom cấu hình này.

## Runtime từng camera — `models/runtime.json`

| Trường trong `cameras[i]` | Ý nghĩa |
|---|---|
| `bypass` | Chủ động bỏ liên động vùng; không được xem là trạng thái vận hành được giám sát bình thường |
| `detect_fps` | Tần suất detect dự kiến, đơn vị frame/giây, không phải ms. Backend giới hạn theo từng camera; chỉ infer sequence mới, không tích hàng đợi frame |
| `confidence` | Ngưỡng tin cậy phát hiện, từ 0 đến 1 |
| `person_frames` | Số frame AI có người liên tiếp để kích hoạt occupancy |
| `empty_frames` | Số frame AI trống liên tiếp để bỏ DỪNG; frame lỗi không được tính là trống |
| `roi_point` | Hiện cố định `center`: xét tâm bounding box |
| `plc_interval_ms` | Trường tương thích cũ; không điều khiển lịch gửi của `PlcLink` hiện tại. Dùng `watchdog_ms` trong `plc.json` |

`rois` và `ignored` chứa polygon theo từng ô, tọa độ chuẩn hóa 0–1. Các trường `alert_*` và `auto_save_*` được giữ tương thích; không phải thông số debounce AI/PLC hiện tại.

## Đo latency (P2)

Terminal hiển thị `P50 / P95 / max`, đơn vị ms, trên cửa sổ tối đa 256 mẫu mỗi chỉ số. P95 dùng nearest-rank; max chỉ là lớn nhất trong cửa sổ, không phải toàn phiên. Thống kê AI và PLC thu ở backend, không phụ thuộc số lần Qt vẽ. Bản tổng hợp `LATENCY` được in ra terminal mỗi 30 giây khi có mẫu AI; không hiển thị bảng latency và không ghi thống kê này vào system log của giao diện. Các mẫu hiện gộp các camera và batch trong phiên ứng dụng; không phải thống kê riêng từng camera. Không cộng P95 từng công đoạn để suy ra P95 tổng.

| Chỉ số | Ranh giới đo |
|---|---|
| `copy_frame_ms` / `copy_batch_ms` | Thời gian host gọi copy/clone một frame / tổng các frame của batch; clone CUDA có thể bất đồng bộ nên đây không phải thời gian GPU copy hoàn tất |
| `frame_age_ms` | Từ publish sau decode tới bắt đầu predict, có gồm thời gian copy batch |
| `predict_ms` | Toàn bộ lời gọi predict trên CPU, gồm các lần chờ GPU và lấy box |
| `pack_ms` | Thời gian host gọi tiền xử lý; không phải thời gian GPU hoàn tất |
| `pack_gpu_ms` | Khoảng CUDA events trên stream tiền xử lý, gồm upload/biến đổi/resize trên stream đó và có thể cả khoảng trống do host cấp lệnh; không phải thời gian kernel thuần. Fill input trên default stream hiện không được tách riêng |
| `trt_ms` | CUDA events bao quanh thực thi TensorRT trên cùng stream |
| `trt_wait_cpu_ms` | Khoảng host phát lệnh TensorRT và đợi stream hoàn tất; có thể gồm tiền xử lý còn đang chạy |
| `nms_ms` | Thời gian host chạy NMS và lấy box về CPU, gồm chờ GPU/D2H, không phải thời gian kernel NMS thuần |
| `decision_ms` | Chuẩn hóa box, xét ROI, debounce và cập nhật yêu cầu word PLC sau predict; không bao gồm giao dịch mạng |
| `frame_to_decision_ms` | Publish sau decode tới hoàn tất cập nhật yêu cầu PLC cho batch; không phải thời gian từ lần đầu người xuất hiện hoặc toàn bộ chuỗi debounce |
| PLC `queue_ms` | Yêu cầu đổi word tới bắt đầu giao dịch gửi revision đó |
| PLC `transaction_ms` | Bắt đầu lời gọi ghi tới phản hồi thành công; có thể gồm connect |
| PLC `command_ms` | Yêu cầu đổi word tới phản hồi thành công của revision đó |
| UI `show_ms` | Publish của ảnh được vẽ tới khi tạo QImage xong; chưa gồm paint lên màn hình |

PLC chỉ lấy mẫu các revision thay đổi ghi thành công, không lấy mẫu watchdog lặp hoặc lần ghi thất bại. Revision bị thay thế trước khi gửi không có ACK và không được tính như thành công. Do vậy P95 không đại diện các lệnh thất bại; cần đọc cùng log lỗi. AI chỉ có mẫu predict thành công; lỗi vẫn đi qua cơ chế P0. Các timestamp bắt đầu sau decode, không bao gồm toàn bộ độ trễ cảm biến/RTSP. SLMP ACK không chứng minh dừng vật lý. Không cộng thống kê AI với thống kê PLC thành latency cùng một frame vì chúng chưa được liên kết end-to-end theo frame/revision.

P2 giữ nguyên copy frame và các điểm đồng bộ CUDA; chưa triển khai P3. Mục đích là thu số liệu để đánh giá chi phí copy và điểm nghẽn, không tuyên bố đã giảm latency.

## Bảo mật và phạm vi

Không đưa URL camera có mật khẩu hoặc cấu hình riêng tại máy vào Git. Các file `.example` chỉ chứa dữ liệu mẫu. Lần thay đổi này không chuyển cấu trúc SLMP, kích thước cố định TensorRT, thuật toán hay tham số nội bộ decode thành cấu hình vận hành.

### Đồng hồ đo trên Windows

Các timestamp publish frame, lịch AI, freshness, quyết định, UI và PLC dùng chung `time.perf_counter()` (QueryPerformanceCounter trên máy hiện tại). Không dùng `time.monotonic()` GetTickCount64 có độ phân giải 15,625 ms để đo latency. Sau thay đổi phải khởi động lại app để không trộn timestamp cũ và mới. Việc sửa đồng hồ không tự giảm thời gian xử lý thực tế. Terminal bổ sung tổng copy/batch, predict tổng và CPU chờ GPU để đối chiếu với TensorRT CUDA events.

## Đo liên kết từng lần yêu cầu DỪNG

Qt ghi `logs/reaction.jsonl` khi nhận mẫu ACK có liên kết camera, sequence frame đầu, revision và các timestamp `perf_counter`; mỗi dòng là một mẫu, không chứa cấu hình PLC hoặc URL. Xem báo cáo ngoại tuyến bằng `python scripts/reaction_report.py logs/reaction.jsonl`. File được nối tiếp giữa các phiên; timestamp chỉ so sánh trong cùng mẫu. Bộ đệm chờ Qt tối đa 256 mẫu, có thể mất mẫu nếu Qt bị chậm hoặc app thoát trước khi ghi; file không tự xoay vòng. Lỗi ghi được báo trên stderr; mẫu vẫn nằm trong bộ đệm để thử lại. Nếu ghi dở, phần append được rollback trước khi thử lại (cần thao tác truncate còn hoạt động). Flush không bảo đảm dữ liệu sống sót qua mất điện.

Bắt đầu tại thời điểm publish sau decode của frame có người đầu tiên đóng góp vào bộ đếm debounce; một frame trống chưa đủ `empty_frames` không reset episode. `first_detect_ms` đến lúc hoàn tất xét kết quả đầu, `debounce_ms` đến quyết định, tiếp theo là thời gian đến enqueue, chờ ghi, giao dịch SLMP, và `total_ms` đến ACK. Mỗi chuyển bit 0→1 có metadata được giữ riêng cho từng vùng đến ACK đầu tiên của lần ghi chứa STOP đó, kể cả lần ghi thành công đầu tiên, vùng khác đổi bit hoặc retry sau lỗi mạng. `request_revision` là revision tạo STOP; `revision` là revision thực sự được ghi và ACK, có thể khác nhau khi gộp lệnh. `enqueued_at` giữ thời điểm yêu cầu ban đầu; `queue_ms` bao gồm thời gian retry/backoff trước giao dịch thành công, `transaction_ms` chỉ đo giao dịch thành công cuối. Tổng các thành phần bằng `total_ms`.

Không tạo mẫu mới cho watchdog, PLC tắt hoặc lỗi chưa có ACK. Xóa bit STOP, BYPASS, fault hoặc reset cấu hình hủy trace đang chờ của vùng; ACK cũ không được gán cho episode mới. Báo cáo chỉ gồm thành công đã ghi, không phản ánh tỷ lệ lỗi hoặc giới hạn thời gian tệ nhất. Đây là ACK yêu cầu DỪNG, không đo cảm biến, mạng camera trước publish, hay máy thực sự dừng.
