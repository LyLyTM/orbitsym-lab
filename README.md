# orbitsym-lab

**Rút gọn đối xứng exact cho mô phỏng phân tán**: tìm hoán vị rank bảo
toàn mọi chương trình và mọi độ trễ, chỉ mô phỏng một đại diện cho mỗi
quỹ đạo (orbit), suy ra timeline còn lại — và đo chính xác điều gì vỡ
khi hai điều kiện của định lý bị phá. Mọi thời gian là `Fraction`.

Lấy cảm hứng từ *ORBIT: Exact Symmetry Reduction for Distributed
Training Simulation* (Song, Asgari, Yu, arXiv:2612.36121, nộp
22/12/2026) — ORBIT tìm đối xứng trước khi mô phỏng, giữ một rank/quỹ
đạo, định lý cơ giới hóa Lean 4 dưới điều kiện độ trễ không phụ thuộc
lưu lượng và simulator đối xử mọi rank như nhau; tác giả công bố khớp
664/664 so ASTRA-sim (187 ca một-rank-mỗi-pipeline-stage sai) và nhanh
92 lần ở 4.096 rank. **Lab này chỉ đọc abstract**, không tái lập
ASTRA-sim/kết quả của tác giả; mô hình dưới đây do lab tự định nghĩa
tường minh để kiểm chứng exact ở quy mô nhỏ.

## Mô hình của lab

- `n` rank, chương trình cố định gồm `compute(dur)`,
  `send(dst, tag, size)` (không chặn, chiếm sender `inject` thời gian,
  đến nơi tại `start + base[src][dst] + size/bw`), `recv(src, tag)`
  (chặn tới khi tin khớp đến), `barrier(dur)` (thả mọi rank tại
  `max + dur`).
- **Đối xứng** = hoán vị π sao cho chương trình của π(i) là chương
  trình của i với peer ánh xạ qua π, và `base[πa][πb] = base[a][b]`
  mọi a, b. Nhóm đối xứng tính brute-force (n ≤ 8) hoặc qua phần tử
  sinh cho họ có cấu trúc lớn; quỹ đạo suy ra từ nhóm.
- **Simulator rút gọn** chạy chỉ các đại diện quỹ đạo: `recv` từ rank
  ngoài quỹ đạo lấy thời gian đến của send tương ứng từ đại diện của
  nó (qua π ánh xạ đại diện → rank đó). Timeline rank còn lại suy ra
  bằng ánh xạ peer. Đối chiếu exact với simulator đầy đủ viết riêng
  (oracle): bằng nhau từng sự kiện, không chỉ finish time.
- Biến thể phá điều kiện: độ trễ phụ thuộc lưu lượng (một kênh chung
  tuần tự hóa mọi send, hòa thì theo rank-id), placement làm độ trễ
  không bất biến, thứ tự trace theo rank-id, injection time > 0.

## Phát hiện chính (exact)

- **Rút gọn đúng tuyệt đối khi đủ điều kiện**: mọi họ có cấu trúc và
  census chương trình ngẫu nhiên đều khớp oracle từng sự kiện.
  Ring/all-to-all-offset/DP×TP grid/torus/data-parallel đều **một quỹ
  đạo**: sự kiện mô phỏng giảm đúng n lần (ring 4.096 rank: 36.864 →
  9 sự kiện theo phần tử sinh quay). Chọn π nào ánh xạ đại diện →
  rank đích cũng cho cùng kết quả (kiểm chứng trực tiếp).
- **Thứ tự trace phá đối xứng lặng lẽ.** All-to-all gửi theo thứ tự
  rank-id tăng dần và master–worker có nhóm đối xứng **tầm thường**
  (|G| = 1, không rút gọn được gì), trong khi cùng giao thức viết theo
  offset tương đối cho |G| = n, một quỹ đạo. Đối xứng "bỏ qua thứ tự
  send/recv độc lập" khôi phục |G| = 720/120 nhưng chỉ exact khi
  `inject = 0`: với inject 1/2, master–worker thật finish
  [8, 9/2, 5, 11/2, 6, 13/2] còn suy luận reorder cho
  [6, 9/2, 9/2, 9/2, 9/2, 9/2] — thứ tự trong trace là thông tin thời
  gian thật, không phải chi tiết trình bày.
- **Placement quyết định quỹ đạo, chương trình thì không đủ.** Ring 8
  rank: độ trễ đều → 1 quỹ đạo; node 4 rank → |G| = 2, 4 quỹ đạo,
  finish [13,13,13,9]×2; node 2 rank → |G| = 4, 2 quỹ đạo. DP×TP 2×3
  trên node 3 rank vẫn một quỹ đạo (finish 18) vì placement khớp cấu
  trúc chương trình. Ngược lại **quỹ đạo mù placement** (chỉ đối xứng
  chương trình) sai **100/100** placement đường thẳng ngẫu nhiên của
  ring 6, lỗi finish tối đa 41 — nhóm thật luôn tầm thường ở các ca
  đó. Một link chậm duy nhất (0→1) cũng giết toàn bộ đối xứng và để
  lại dấu vết finish [9,18,18,18,9,9] ở độ trễ 10.
- **Độ trễ phụ thuộc lưu lượng + hòa theo rank-id phá vỡ suy luận
  quỹ đạo ngay ở 2 rank**: chương trình/độ trễ đối xứng hoàn hảo,
  độc lập thì finish [5,5], kênh chung tuần tự hóa cho [9,5].
  All-to-all n = 6: độc lập [3]×6, kênh chung [28,29,30,31,32,27] —
  mọi rank một finish khác nhau dù "đối xứng" trên giấy.
- **Một đại diện mỗi pipeline stage sai ngay cả khi hoàn toàn đều**:
  pipeline 5 stage finish [3,6,9,12,15], các stage giữa cùng "hình
  dạng chương trình" nhưng finish 6/9/12; suy luận theo hình dạng cho
  [3,6,6,6,15], lỗi tối đa tăng tuyến tính theo số stage (n = 8: 15).
  Pipeline không có đối xứng nào để rút gọn (|G| = 1) — vị trí trong
  chuỗi là danh tính.
- **Barrier cứu finish time, không cứu timeline**: ring một link chậm
  cộng barrier mỗi vòng + barrier cuối cho finish bằng nhau tuyệt đối
  (75/2 mọi rank) dù |G| = 1; data-parallel một rank compute chậm gấp
  3 vẫn finish đều 27. Đồng bộ cuối làm finish-time inference đúng
  vượt ngoài phạm vi định lý, nhưng timeline trung gian vẫn khác.
- **Đối xứng là của cấu trúc, không phải của trace ngẫu nhiên**:
  400 chương trình ngẫu nhiên (n = 4, 5) đều |G| = 1 — rút gọn exact
  nhưng giảm 0 sự kiện. Giá trị của ORBIT nằm ở collectives có cấu
  trúc và placement khớp, không ở trace tùy ý.

## Kiểm chứng

- Oracle độc lập: simulator đầy đủ mọi rank đối chiếu simulator rút
  gọn từng sự kiện (start/end/op đã ánh xạ) trên mọi họ + census;
  phần tử sinh torus/ring kiểm tra là đối xứng thật ở quy mô nhỏ
  trước khi dùng cho quy mô 4.096.
- 24 test `unittest`, thư viện chuẩn thuần. Benchmark 8 bảng:
  `python3 -m benchmarks.bench`; test: `python3 -m unittest discover -s tests`.

## Giới hạn

Chỉ đọc abstract của bài gốc; mô hình hình thức, quy tắc chọn đại diện
mặc định và cách ORBIT tính thời gian đến của rank bị loại trong
ASTRA-sim cần toàn văn. Mô hình lab là point-to-point + barrier với độ
trễ cộng tính; collective thật (ring allreduce theo chunk, hierarchical)
chỉ xấp xỉ qua các họ chương trình ở đây, và kênh chung là mô hình
tranh chấp tối thiểu, không phải mô hình mạng đầy đủ.

## English summary

Exact symmetry reduction for message-level distributed simulation,
inspired by arXiv:2612.36121 (abstract only; the authors' ASTRA-sim
results are not reproduced). Permutations preserving every program and
every delay define rank orbits; the reduced simulator runs one
representative per orbit and infers the rest, checked event-by-event
against an independent full simulator with exact Fraction times. Key
findings: structured collectives collapse to one orbit (events drop by
exactly n, ring at 4,096 ranks: 36,864 -> 9); rank-id trace order
silently kills all-to-all and master-worker symmetry (trivial group)
while offset order restores it, and reorder-insensitive symmetry is
exact only at zero injection time; placement, not program text, decides
orbits (placement-blind orbits are wrong on 100/100 random ring
placements, max finish error 41); traffic-dependent delay with rank-id
tie-breaking breaks orbit inference already at 2 ranks ([5,5] -> [9,5]);
one representative per pipeline stage is wrong even when perfectly
uniform; a final barrier restores finish-time equality beyond the
theorem's scope; and random programs have trivial symmetry (400/400),
so the reduction's value lives in structured collectives with matching
placement.
