# Kết quả kiểm thử theo ánh sáng

Nguồn: ảnh GIẢ LẬP trên máy, không thay được ảnh chụp thật. Chế độ ảnh: `scan`. CER là tỉ lệ lỗi ký tự, càng thấp càng tốt.

| Điều kiện | Số ảnh | Góc đúng (IoU ≥ 0,9) | IoU trung bình | CER trung bình | Giây/ảnh | Lỗi |
|---|---|---|---|---|---|---|
| Đủ sáng | 1 | 1/1 | 0,995 | 0,0% | 2,3 | 0 |
| Thiếu sáng (còn 35%) | 1 | 1/1 | 0,993 | 0,0% | 1,7 | 0 |
| Rất tối (còn 15%), nhiễu hạt | 1 | 1/1 | 0,992 | 0,5% | 2,0 | 0 |
| Cháy sáng | 1 | 1/1 | 0,996 | 0,1% | 1,8 | 0 |
| Đèn vàng | 1 | 1/1 | 0,991 | 0,0% | 1,8 | 0 |
| Sáng lệch một bên | 1 | 1/1 | 0,995 | 0,0% | 1,9 | 0 |
| Bóng đổ vừa (còn 65%) | 1 | 1/1 | 0,995 | 0,1% | 1,8 | 0 |
| Bóng đổ đậm (còn 50%) | 1 | 1/1 | 0,995 | 0,0% | 1,8 | 0 |
| Mờ nhòe | 1 | 1/1 | 0,995 | 11,2% | 2,3 | 0 |
| Ảnh nhỏ (640 px) | 1 | 1/1 | 0,995 | 1,1% | 1,6 | 0 |
| Giấy trắng trên nền trắng | 1 | 0/1 | 0,518 | 0,8% | 2,1 | 0 |
