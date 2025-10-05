# API Documentation

## Tổng quan

Unified Backend Service cung cấp các API endpoints để thực hiện clustering và tiering cho hệ thống phân tích doanh nghiệp. Service kết hợp chức năng từ cả `backend_cluster` và `backend_tier`.

## Base URL
```
http://localhost:5000
```

## Endpoints

### 1. Health Check

#### `GET /meta`
Kiểm tra trạng thái service.

**Response:**
```json
{
  "status": "ok",
  "service": "unified-backend"
}
```

---

### 2. Clustering Endpoints

#### `POST /cluster/run`
Chạy clustering pipeline hoàn chỉnh với embedding matrices.

**Request Body:**
```json
{
  "k": 8,                    // hoặc [5, 8, 10] - số clusters
  "lambda": 11.3,            // hoặc "lam" - trọng số cho V matrix
  "pca_dim": 128,            // chiều PCA cho V matrix
  "W": [0.3, 0.3, 0.3, 0.1], // trọng số cho Q matrix (optional)
  "data_company": [...],     // dữ liệu doanh nghiệp (optional)
  "level_value": ["A", "B"], // lọc theo sector (optional)
  "year": 2024,              // lọc theo năm (optional)
  "dataset_id": "default",   // ID dataset (optional)
  "industry_field": "ma_nganh", // tên field industry (optional)
  "force_from_files": true   // đọc từ files thay vì data_company
}
```

**Response:**
```json
{
  "dataset_id": "default",
  "level_value": ["A", "B"],
  "best_k": 8,
  "n_samples": 1500,
  "companies": {
    "0100100008": {
      "taxcode": "0100100008",
      "label": 2,
      "pca_V": [0.123, -0.456],
      "size": 1.23,
      "industryCode": "A",
      "industryName": "Nông nghiệp",
      "industryPath": "A-1-11-111",
      // ... các fields khác từ CSV
    }
  },
  "industryCodes": ["A", "B", "C"],
  "industry_field": "ma_nganh",
  "metrics": [
    {
      "k": 5,
      "inertia": 1234.56,
      "n_iter": 15,
      "counts_by_label": {"0": 300, "1": 250, "2": 200, "3": 150, "4": 100},
      "silhouette": 0.45,
      "calinski_harabasz": 234.56,
      "davies_bouldin": 1.23
    }
  ],
  "metrics_best": { /* metrics cho best_k */ },
  "labels_csv": "/path/to/cluster_labels_k8_20241218_143022.csv"
}
```

#### `POST /classify/companies`
Phân loại doanh nghiệp mới bằng KNN dựa trên models đã train.

**Request Body:**
```json
{
  "companies": [
    {
      "sector_unique_id": "46413",
      "features": {
        "STD_RTD71": 0.3741207161764617,
        "empl_qtty": 6132.0,
        "STD_RTD1": 1.4298459294882604
      },
      "taxcode": "0100100008",
      "yearreport": 2022,
      "length_report": 5
    }
  ],
  "k": 5  // số neighbors cho KNN (optional, default: 5)
}
```

**Response:**
```json
{
  "total_companies": 1,
  "processed_companies": 1,
  "successful_predictions": 1,
  "k_neighbors_used": 5,
  "companies": [
    {
      "sector_unique_id": "46413",
      "features": { /* original features */ },
      "taxcode": "0100100008",
      "yearreport": 2022,
      "length_report": 5,
      "sector": "G",
      "cluster_label": 2
    }
  ]
}
```

---

### 3. Processing Endpoints

#### `POST /process`
Xử lý CSV file cho single-feature clustering.

**Request:**
- **Method:** POST
- **Content-Type:** multipart/form-data
- **Body:** `file` (CSV file)
- **Query Parameters:**
  - `feature`: Tên cột feature (default: "STD_RTD71")
  - `algorithm`: Thuật toán clustering ("kmeans" hoặc "dbscan", default: "kmeans")
  - `format`: Format output ("json" hoặc "csv", default: "json")

**Response (JSON):**
```json
{
  "items": [
    {
      "taxcode": "0106704408",
      "sector_unique_id": 45119,
      "STD_RTD71": 0.4588137659478238,
      "STD_RTD71_normalized": 0.6761114928922228,
      "cluster_label": 1
    }
  ]
}
```

**Response (CSV):**
```csv
taxcode,sector_unique_id,STD_RTD71,STD_RTD71_normalized,cluster_label
0106704408,45119,0.4588137659478238,0.6761114928922228,1
```

#### `POST /process-json`
Xử lý JSON data cho single-feature clustering.

**Request Body:**
```json
[
  {
    "taxcode": "0106704408",
    "sector_unique_id": 45119,
    "STD_RTD71": 0.4588137659478238
  }
]
```

**Query Parameters:** Giống như `/process`

**Response:** Giống như `/process`

---

### 4. Tiering Endpoints

#### `POST /tiers/all`
Tính tiers cho toàn bộ dữ liệu từ tất cả sectors (A-S).

**Request Body:**
```json
{
  "indicators": ["STD_RTD97", "STD_RTD91"],  // List[str] - required
  "weights": [0.7, 0.3],                     // Optional[List[float]]
  "k": 8,                                    // Optional[int] - default: 8
  "algorithm": "kmeans"                       // Optional[str] - default: "kmeans"
}
```

**Response:**
```json
{
  "indicators": ["STD_RTD97", "STD_RTD91"],
  "weights": [0.7, 0.3],
  "algorithm": "kmeans",
  "k": 8,
  "tier_labels": ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"],
  "boundaries": [
    ["-inf", 0.15],
    [0.15, 0.25],
    [0.25, 0.35],
    [0.35, 0.45],
    [0.45, 0.55],
    [0.55, 0.65],
    [0.65, 0.75],
    [0.75, "inf"]
  ],
  "result_df_shape": [1500, 8],
  "cache_file": "cache/tiers/all_sector_None_STD_RTD97_STD_RTD91_kmeans.csv",
  "success": true
}
```

#### `POST /tiers/cluster`
Tính tiers cho 1 sector cụ thể. Nếu có `cluster_label` → lọc theo cluster trước khi tính.

**Request Body:**
```json
{
  "sector": "G",                               // str - required
  "indicators": ["STD_RTD97", "STD_RTD91"],   // List[str] - required
  "weights": [0.7, 0.3],                      // Optional[List[float]]
  "cluster_label": 2,                          // Optional[int]
  "k": 8,                                      // Optional[int] - default: 8
  "algorithm": "kmeans"                        // Optional[str] - default: "kmeans"
}
```

**Response:**
```json
{
  "sector": "G",
  "indicators": ["STD_RTD97", "STD_RTD91"],
  "weights": [0.7, 0.3],
  "cluster_label": 2,
  "algorithm": "kmeans",
  "k": 8,
  "tier_labels": ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"],
  "boundaries": [
    ["-inf", 0.12],
    [0.12, 0.22],
    [0.22, 0.32],
    [0.32, 0.42],
    [0.42, 0.52],
    [0.52, 0.62],
    [0.62, 0.72],
    [0.72, "inf"]
  ],
  "result_df_shape": [150, 6],
  "cache_file": "cache/tiers/G_2_STD_RTD97_STD_RTD91_kmeans.csv",
  "success": true
}
```

#### `GET /indicator`
Lấy danh sách các indicators có sẵn.

**Response:**
```json
{
  "indicators": {
    "STD_RTD146": "FFO / Nợ vay",
    "STD_RTD71": "Hệ số Nợ vay/Vốn CSH - PTC",
    "STD_RTD96": "Tổng nợ vay thuần/EBITDA",
    // ... tất cả indicators
  }
}
```

#### `POST /score`
Gán nhãn tiers cho danh sách companies dựa trên danh sách indicators và (tuỳ chọn) weights. Nếu `sector` rỗng → dùng thang toàn bộ (compute_tiers_all), nếu có `sector` → dùng theo sector (compute_tiers_sector). Nếu cache chưa có sẽ tự tạo.

**Request Body:**
```json
[
  {
    "taxcode": "0100100001",
    "sector": null,
    "cluster_label": null,
    "indicators": ["STD_RTD97", "STD_RTD91"],
    "weights": [0.7, 0.3],
    "STD_RTD97": 0.42,
    "STD_RTD91": 0.35
  },
  {
    "taxcode": "0100100002",
    "sector": "G",
    "cluster_label": null,
    "indicators": ["STD_RTD97"],
    "STD_RTD97": 0.78
  },
  {
    "taxcode": "0100100003",
    "sector": "A",
    "cluster_label": 2,
    "indicators": ["STD_RTD71", "STD_RTD1"],
    "weights": [1.0, 1.0],
    "STD_RTD71": 0.12,
    "STD_RTD1": 1.25
  }
]
```

**Response:** (chỉ giữ companies có ít nhất một score khác null)
```json
{
  "total_companies": 3,
  "scored_companies": 3,
  "companies": [
    {
      "taxcode": "0100100001",
      "sector": null,
      "cluster_label": null,
      "scores": [
        {"indicator": "STD_RTD97+STD_RTD91", "tier": "T6"}
      ]
    },
    {
      "taxcode": "0100100002",
      "sector": "G",
      "cluster_label": null,
      "scores": [
        {"indicator": "STD_RTD97", "tier": "T4"}
      ]
    },
    {
      "taxcode": "0100100003",
      "sector": "A",
      "cluster_label": 2,
      "scores": [
        {"indicator": "STD_RTD71+STD_RTD1", "tier": "T5"}
      ]
    }
  ]
}
```

---

## Error Responses

Tất cả endpoints có thể trả về error responses với format:

```json
{
  "error": "Error message description",
  "detail": "Detailed error information"
}
```

**HTTP Status Codes:**
- `200`: Success
- `400`: Bad Request (invalid parameters)
- `422`: Unprocessable Entity (validation errors)
- `500`: Internal Server Error



## Examples

### Example 1: Clustering Pipeline
```bash
curl -X POST http://localhost:5000/cluster/run \
  -H "Content-Type: application/json" \
  -d '{
    "k": [5, 8, 10],
    "lambda": 11.3,
    "pca_dim": 128,
    "level_value": ["A", "B"],
    "year": 2024
  }'
```

### Example 2: Process CSV
```bash
curl -X POST "http://localhost:5000/process?feature=STD_RTD71&algorithm=kmeans&format=json" \
  -F "file=@data.csv"
```

### Example 3: Tiering Workflow
```bash
# Step 1: Compute tiers for all sectors
curl -X POST http://localhost:5000/tiers/all \
  -H "Content-Type: application/json" \
  -d '{
    "indicators": ["STD_RTD97", "STD_RTD91"],
    "weights": [0.7, 0.3],
    "k": 8,
    "algorithm": "kmeans"
  }'

# Step 2: Compute tiers for specific sector
curl -X POST http://localhost:5000/tiers/cluster \
  -H "Content-Type: application/json" \
  -d '{
    "sector": "G",
    "indicators": ["STD_RTD97"],
    "k": 8,
    "algorithm": "kmeans"
  }'

# Step 3: Score companies
curl -X POST http://localhost:5000/score \
  -H "Content-Type: application/json" \
  -d '[
    {
      "taxcode": "0100100008",
      "sector": "G",
      "cluster_label": 0,
      "features": {
        "STD_RTD71": 0.374,
        "empl_qtty": 6132,
        "STD_RTD1": 1.429
      },
      "sector_unique_id": "46413",
      "yearreport": 2022,
      "length_report": 5
    }
  ]'
```

### Example 4: Score Companies (Direct Input)
```bash
curl -X POST http://localhost:5000/score \
  -H "Content-Type: application/json" \
  -d '[
    {
      "taxcode": "0100100008",
      "sector": "G",
      "cluster_label": 0,
      "features": {
        "STD_RTD71": 0.374,
        "empl_qtty": 6132,
        "STD_RTD1": 1.429
      },
      "sector_unique_id": "46413",
      "yearreport": 2022,
      "length_report": 5
    }
  ]'
```

## Data Requirements

### Clustering Data
- `names.json`: Sector names tree với embeddings
- `company_matching.jsonl`: Mapping giữa taxcode và sector paths
- `v2_tiny_ratio.csv`: Company data với features
- `clustered_data/{A..T}.csv`: Pre-trained KNN models

### Tiering Data
- `all_data/{A..T}.csv`: Sector-specific data với cluster labels

## Performance Notes

- Clustering pipeline có thể mất vài phút với dataset lớn
- Tiering computation được cache để tối ưu performance
- KNN classification nhanh hơn clustering pipeline
- Single-feature processing nhanh nhất
