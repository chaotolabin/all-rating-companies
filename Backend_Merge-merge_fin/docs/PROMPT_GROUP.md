group_field_mapping = {
        "Đòn bẩy và Khả năng trả nợ": [
            "STD_RTD146", "STD_RTD71", "STD_RTD96", "STD_RTD97",
            "STD_RTD98", "STD_RTD99", "STD_RTD1", "STD_RTD72", "STD_RTD148"
        ],
        "Hiệu quả hoạt động": [
            "STD_RTD74", "STD_RTD76", "STD_RTD77", "STD_RTD78",
            "STD_RTD81", "STD_RTD64", "STD_RTD75"
        ],
        "Quy mô": [
            "STD_RTD13", "STD_RTD14", "STD_RTD31", "empl_qtty"
        ],
        "Khả Năng Sinh Lời": [
            "STD_RTD26", "STD_RTD8", "STD_RTD82", "STD_RTD83",
            "STD_RTD84", "STD_RTD85", "STD_RTD86", "STD_RTD9"
        ],
        "Khả Năng Tăng Trưởng": [
            "STD_RTD11", "STD_RTD28", "STD_RTD87", "STD_RTD88", "STD_RTD89"
        ],
        "Khả Năng Thanh Khoản": [
            "STD_RTD118", "STD_RTD92", "STD_RTD93", "STD_RTD94",
            "STD_RTD95", "STD_RTD147"
        ]
    } 
với các chỉ số như thế này, hãy tạo cho tôi cấu trúc file với pipe-line hoạt động như sau: 
1. Với mỗi doanh nghiệp, sẽ tạo trường dữ liệu mới bằng cách cộng trung bình có trọng số các chỉ số trong trường đó lại (Lưu ý: trường nào có tính chất "high_good" thì lấy dấu dương, còn "low_good" thì lấy dấu âm) các trọng số này để mặc định là 1 và có thể thay đổi bởi người dùng.

2. Lấy dữ liệu từ data/all_data, sau khi chạy qua pipeline bên trên sẽ thu được dữ liệu mới được lưu vào data_group_indicators với định dạng như sau: 
 - file A.csv trong data/all_data sau khi được tổng hợp sẽ được lưu vào trong data/data_group_indicators với tên A_group.csv gồm các trường sau: taxcode,cluster_label,sector_unique_id,yearreport,length_report, leverage, efficiency, scale, profitability, growth, liquidity
 - Lặp lại với tất cả các file trong all_data

