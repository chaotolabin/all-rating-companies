# Tổng quan

Cung cấp dịch vụ phân cụm doanh nghiệp, tính toán chỉ số cụm và bổ sung thông tin ngành, đồng thời xuất kết quả ra CSV trong cache.

## Kiến trúc

- API
  - 2 API chính: `/cluster/run` (phân cụm) và `/classify/companies` (đánh giá doanh nghiệp mới)
  - Nhận request, gọi service, trả JSON/CSV.
  - Tệp: `src/api/routes.py`, `src/main.py`.
- Service (điều phối)
  - Xác thực tham số, tiền xử lý, phân cụm, tính metric, enrich dữ liệu, ghi CSV.
  - Tệp: `src/core/clustering/service/clustering_service.py`.
- Clustering Core
  - Thuật toán và chỉ số phân cụm.
  - Tệp: `src/core/clustering/cluster_core/cluster_kmeans.py`, `metrics.py`.
- Preprocessing
  - Xây dựng embedding/matrix, PCA 2D, trả về: `E`, `pca_2d`, `taxcodes`, `sizes`.
  - Tệp: `src/core/clustering/preprocessing/pipeline.py`, `io.py`.
- Enrichment
  - Bổ sung mã/ngành/tên ngành từ trie, mapping công ty.
  - Tệp: `src/core/clustering/service/company_enrichment_service.py`, và nguồn: `sector_trie.py`, `get_base_data.py`.

## Luồng xử lý

1) API nhận request và chuyển vào `run_clustering`.
2) `validate_and_parse` chuẩn hóa tham số.
3) `run_preprocessing(...)` trả về `E`, `pca_2d`, `taxcodes`, `sizes`.
4) Chạy KMeans theo danh sách k, tính các metric (silhouette, CH, DB, inertia).
5) Chọn k tốt nhất (ưu tiên silhouette, dự phòng inertia).
6) Enrich thông tin ngành, tạo `companies` map.
7) Ghi CSV: `cache/cluster/scale/cluster_lvl{level}_k{bestK}_lam{lam}_{timestamp}.csv`.

## Thành phần chính

- `src/core/clustering/service/clustering_request_validator.py`
- `src/core/clustering/service/clustering_service.py`
- `src/core/clustering/service/company_enrichment_service.py`
- `src/core/clustering/preprocessing/{pipeline.py, io.py, sector_trie.py, get_base_data.py}`
- `src/core/clustering/cluster_core/{cluster_kmeans.py, metrics.py}`

## Tham số cấu hình (thường dùng)

- `k_list`: danh sách k để thử.
- `lam` (hoặc `lambda`): hệ số sử dụng trong preprocessing; dùng trong tên file CSV.
- `pca_dim`: số chiều PCA.
- `W`: tham số trọng số (tùy hiện thực).
- `data_company`: chọn/tệp dữ liệu đầu vào (tùy).
- `force_from_files`: ép đọc từ tệp đã chuẩn bị.
- `level_value`: cấp ngành dùng cho enrich/matching.
- `year`: lọc theo năm (tùy chọn).
- `industry_field_req`: tên cột ngành trong CSV đầu vào (tùy chọn).

## Cấu trúc thư mục (rút gọn)

- `src/`
  - `api/` (API entry point)
  - `core/clustering/`
    - `cluster_core/` (thuật toán, metric)
    - `preprocessing/` (pipeline, IO, trie)
    - `service/` (điều phối, enrich, validate)
- `cache/cluster/scale/` (CSV sinh ra)
- `data/` (dữ liệu đầu vào)

## Input mẫu cho API

- Với `/cluster/run`:
- Input sample: 
```json
{
    "k" : [3, 5], 
    "level_value" : "A",
    "pca_dim" : 128,
    "lambda" : 0.5
}
```
-Output sample:
```json
{
    "best_k": 5,
    "companies":{
      "0100101509": {
          "industryCode": "A",
            "industryName": "Trồng cây cà phê",
            "industryPath": "A-1-12-126-1260",
            "label": 2,
            "length_report": "5",
            "pca_V": [
                0.019495188649901747,
                0.06459788487793211
            ],
            "sector_unique_id": "1260",
            "size": 0.7352795124203386,
            "taxcode": "0100101509",
            "yearreport": "2024"
      }
    },

    "metrics": [
        {
            "calinski_harabasz": 33.80409986050523,
            "counts_by_label": {
                "0": 90,
                "1": 41,
                "2": 32
            },
            "davies_bouldin": 1.6307648029963648,
            "inertia": 12.804390395305795,
            "k": 3,
            "n_iter": 4,
            "silhouette": 0.27048655743991123
        },
        {
            "calinski_harabasz": 32.04167543607543,
            "counts_by_label": {
                "0": 51,
                "1": 41,
                "2": 39,
                "3": 10,
                "4": 22
            },
            "davies_bouldin": 1.4459164580369495,
            "inertia": 10.056915866794597,
            "k": 5,
            "n_iter": 3,
            "silhouette": 0.3148726657817732
        }
    ],
    "metrics_best": {
        "calinski_harabasz": 32.04167543607543,
        "counts_by_label": {
            "0": 51,
            "1": 41,
            "2": 39,
            "3": 10,
            "4": 22
        },
        "davies_bouldin": 1.4459164580369495,
        "inertia": 10.056915866794597,
        "k": 5,
        "n_iter": 3,
        "silhouette": 0.3148726657817732
    },
    "n_samples": 163
}
```


- Với `/classify/companies`:
- Input sample:

```json
{
    "companies": [
        {
            "taxcode": "0100100008",
            "sector_unique_id": "46413",
            "yearreport": 2022,
            "length_report": 5,
            "features": {
                "empl_qtty": 6132.0,
                "STD_RTD146": 0.1781383557744278,
                "STD_RTD71": 0.3741207161764617,
                "STD_RTD96": 4.596509725650529,
                "STD_RTD97": 6.6864117420939735,
                "STD_RTD98": -0.2108779249659391,
                "STD_RTD99": -2.8824090067144565,
                "STD_RTD1": 1.4298459294882604,
                "STD_RTD72": 0.153540383685473,
                "STD_RTD148": 4.87141453245363,
                "STD_RTD74": 4.483261327033508,
                "STD_RTD76": 0.7823628601465016,
                "STD_RTD77": 0.0512084770374026,
                "STD_RTD78": 0.1619771245510531,
                "STD_RTD81": 91.8669083051704,
                "STD_RTD64": 7.464660888589531,
                "STD_RTD75": 5.442856549159517,
                "STD_RTD13": 8543000995892.0,
                "STD_RTD14": 5974770301965.0,
                "STD_RTD31": 1375057176046.0,
                "STD_RTD26": 0.3161463520193703,
                "STD_RTD8": 0.0305950947928251,
                "STD_RTD82": 0.0421495190747473,
                "STD_RTD83": 0.2364644639126792,
                "STD_RTD84": -0.1362858178122266,
                "STD_RTD85": -0.0132155006995811,
                "STD_RTD86": 0.1888852816570525,
                "STD_RTD9": 0.043016865056978,
                "STD_RTD11": -0.163450134615411,
                "STD_RTD28": 0.0597972745346027,
                "STD_RTD87": -0.0601674462330797,
                "STD_RTD88": 0.0127545665745962,
                "STD_RTD89": -0.0206688898443121,
                "STD_RTD118": 1.1123457018541,
                "STD_RTD92": 2.540435089698045,
                "STD_RTD93": 2.209298116944523,
                "STD_RTD94": 0.1531385651299867,
                "STD_RTD95": -0.9756153148702518,
                "STD_RTD147": 0.8497527575929522,
                "STD_RTD60": 434719310025.0,
                "STD_RTD61": 2092192374319.0005
            }
        },
        {
            "taxcode": "0100100008",
            "sector_unique_id": "46413",
            "yearreport": 2023,
            "length_report": 5,
            "features": {
                "empl_qtty": 6132.0,
                "STD_RTD146": 0.1096772134707459,
                "STD_RTD71": 0.3429438328600261,
                "STD_RTD96": 5.397380327132508,
                "STD_RTD97": 2.8253373865696108,
                "STD_RTD98": -0.0113731319210272,
                "STD_RTD99": -0.7144520219076634,
                "STD_RTD1": 1.3852449836541731,
                "STD_RTD72": 0.1252106917133481,
                "STD_RTD148": 5.723555168718914,
                "STD_RTD74": 4.029600465567905,
                "STD_RTD76": 0.9454362096563308,
                "STD_RTD77": 0.0445235332309814,
                "STD_RTD78": 0.1723877401441676,
                "STD_RTD81": 122.25086566256716,
                "STD_RTD64": 9.169261547081607,
                "STD_RTD75": 4.445677713366924,
                "STD_RTD13": 8018877835029.0,
                "STD_RTD14": 5788779551380.0,
                "STD_RTD31": 1427532432102.0,
                "STD_RTD26": 0.2582755200210091,
                "STD_RTD8": 0.0151614291731922,
                "STD_RTD82": 0.0353760811805536,
                "STD_RTD83": 0.1850932293537695,
                "STD_RTD84": -0.0653109495401911,
                "STD_RTD85": 0.0151960116885456,
                "STD_RTD86": 0.0879495790159597,
                "STD_RTD9": 0.0213457464796307,
                "STD_RTD11": -0.516606424919664,
                "STD_RTD28": 0.0381622357020043,
                "STD_RTD87": -0.1873755674756597,
                "STD_RTD88": -0.0613511763740903,
                "STD_RTD89": -0.031129355805332,
                "STD_RTD118": 1.050615426248527,
                "STD_RTD92": 3.29274550496559,
                "STD_RTD93": 2.892612036153482,
                "STD_RTD94": 0.141335071987452,
                "STD_RTD95": -0.0449424268554554,
                "STD_RTD147": 0.7216808509536035,
                "STD_RTD60": 368696681248.0,
                "STD_RTD61": 1887800053775.0
            }
        }
    ],
    "k": 5
}
```

```json
{
    "companies": [
        {
            "cluster_label": 0,
            "features": {
                "..."
            },
            "length_report": 5,
            "sector": "G",
            "sector_unique_id": "46413",
            "taxcode": "0100100008",
            "yearreport": 2022
        },
        {
            "cluster_label": 0,
            "features": {
                "..."
            },
            "length_report": 5,
            "sector": "G",
            "sector_unique_id": "46413",
            "taxcode": "0100100008",
            "yearreport": 2023
        }
    ],
    "k_neighbors_used": 5,
    "processed_companies": 2,
    "successful_predictions": 2,
    "total_companies": 2
}
```

## Chạy

- Chạy từ thư mục gốc để Python nhận diện package `src`: `python -m src.main`.
- Xuất CSV: `cache/cluster/scale/...`.
