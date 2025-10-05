# Backend_Merge - Unified Service cho Clustering và Tiering

[![python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![flask](https://img.shields.io/badge/Flask-2.0+-blue.svg)](https://flask.palletsprojects.com/)
[![sklearn](https://img.shields.io/badge/scikit--learn-1.0+-orange.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Backend thống nhất kết hợp hai chức năng cốt lõi: **clustering (phân cụm)** và **tiering (xếp hạng chỉ số)** cho hệ thống phân tích doanh nghiệp. Dự án được xây dựng theo kiến trúc clean code, tuân thủ các nguyên tắc SOLID và được thiết kế để dễ dàng mở rộng.

## 📋 Mục lục

- [Tổng quan](#tổng-quan)
- [Kiến trúc](#kiến-trúc)
- [Tính năng chính](#tính-năng-chính)
- [Cài đặt](#cài-đặt)
- [Chạy ứng dụng](#chạy-ứng-dụng)
- [API Endpoints](#api-endpoints)
- [Dữ liệu đầu vào](#dữ-liệu-đầu-vào)
- [Examples](#examples)
- [Kiến trúc chi tiết](#kiến-trúc-chi-tiết)
- [Testing](#testing)
- [Khắc phục sự cố](#khắc-phục-sự-cố)
- [Đóng góp](#đóng-góp)
- [Giấy phép](#giấy-phép)

## 🎯 Tổng quan

Backend_Merge là một unified backend service được kết hợp từ `backend_cluster` và `backend_tier`. Nó cung cấp:

- **Clustering Pipeline**: Phân cụm doanh nghiệp dựa trên embeddings và các chỉ số tài chính
- **Tiering System**: Xếp hạng các chỉ số thành các mức T1-T8
- **KNN Classification**: Phân loại doanh nghiệp mới dựa trên models đã học
- **Performance Monitoring**: Theo dõi chất lượng clustering thông qua các metrics

Dự án được viết bằng Python, sử dụng Flask framework, với architecture clean và dễ maintain.

## 🏗️ Kiến trúc

```
Backend_Merge/
├── src/                          # Source code
│   ├── api/                      # REST API layer
│   │   ├── routes.py            # API endpoints
│   │   ├── schemas.py           # Request/Response schemas
│   │   └── dependencies.py      # Middleware/dependencies
│   ├── core/                     # Business logic core
│   │   ├── clustering/           # Clustering services
│   │   └── tiering/             # Tiering services
│   ├── infra/                    # Infrastructure layer
│   │   ├── storage/             # Data storage utilities
│   │   └── exporters/           # Export utilities
│   ├── utils/                    # Shared utilities
│   ├── config.py                # Configuration
│   ├── main.py                  # Entry point
│   └── tests/                   # Test suites
├── data/                         # Data files
│   ├── all_data/                # CSV theo sector (A.csv .. T.csv)
│   └── data_cluster/            # Clustering data
├── docs/                         # Documentation
└── requirements.txt             # Dependencies
```

## ✨ Tính năng chính

### 🔍 Clustering Pipeline
- Xây dựng embedding matrices V (sector) và Q (scale)
- KMeans clustering với multiple k values
- Auto-selection of optimal k dựa trên silhouette score
- KNN classification cho new companies
- Comprehensive metrics: Silhouette, Calinski-Harabasz, Davies-Bouldin

### 📊 Tiering System
- KMeans-based tier computation (T1-T8)
- Sector-wide và cluster-specific tiering
- Feature normalization và outlier handling
- Result caching để tối ưu performance
- Mapping values thành tier labels

### 🛠️ API Features
- RESTful API với comprehensive endpoints
- Multi-format input support (JSON, CSV)
- Flexible request parameters
- Detailed error handling và validation
- CORS support cho frontend integration

## 🚀 Cài đặt

### Yêu cầu hệ thống
- Python 3.8+
- pip (Python package manager)
- Git

### Cài đặt bước một

```bash
# 1. Clone repository (nếu chưa có)
git clone https://github.com/tranminhduc9/Backend_Merge.git
cd Backend_Merge

# 2. Tạo virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 3. Cài đặt dependencies
pip install -r requirements.txt
```

### Data Setup (quan trọng!)
Đảm bảo thư mục `data/` có cấu trúc như sau:

```
data/
├── all_data/                    # CSV files cho tiering
│   ├── A.csv                    # Sector A
│   ├── B.csv                    # Sector B
│   ├── ...
│   └── T.csv                    # Sector T
└── data_cluster/                # Files cho clustering
    ├── company_matching.jsonl  # Mapping sector_id ↔ paths
    ├── embedding.txt           # Sector embeddings
    ├── name.txt                # Sector names
    └── names.json              # Sector tree
```

**Lưu ý**: Nếu thiếu file dữ liệu, một số endpoints sẽ báo lỗi.

## ▶️ Chạy ứng dụng

### Development Mode
```bash
python -m src.main
```
- Server chạy tại: `http://localhost:5000`
- Auto-reload khi code thay đổi
- Debug mode enabled

### Production Deployment
```bash
# Cài đặt production server (ví dụ: gunicorn)
pip install gunicorn

# Chạy với gunicorn
gunicorn --bind 0.0.0.0:5000 src.main:create_app()
```

## 🌐 API Endpoints

### Core Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `GET /meta` | **Health Check** | Kiểm tra trạng thái service |
| `POST /cluster/run` | **Clustering Pipeline** | Chạy clustering hoàn chỉnh |
| `POST /classify/companies` | **KNN Classification** | Phân loại companies mới |
| `POST /tiers/all` | **Tiering All** | Tính tiers toàn dữ liệu |
| `POST /tiers/cluster` | **Tiering Cluster** | Tính tiers cho cụ thể cluster |
| `GET /indicator` | **Indicators** | Danh sách chỉ số có sẵn |
| `POST /score` | **Feature Scoring** | Convert values → tier labels |

### Chi tiết xem [API Documentation](docs/API.md)

## 📁 Dữ liệu đầu vào

### Clustering Data
- `company_matching.jsonl`: Map `sector_id` ↔ sector paths
- `names.json`, `name.txt`, `embedding.txt`: Reference data
- `v2_tiny_ratio.csv` (generated): Combined company data

### Tiering Data
- `all_data/{A..T}.csv`: Sector-specific CSV files
- Format: Có cột `sector`, `cluster_label`, và các feature columns

## 💡 Examples

### 1. Clustering Pipeline
```bash
curl -X POST http://localhost:5000/cluster/run \
  -H "Content-Type: application/json" \
  -d '{
    "k": [5, 8, 10],
    "pca_dim": 128,
    "level_value": ["A", "B"],
    "year": 2024
  }'
```

### 2. Compute Tiers
```bash
curl -X POST http://localhost:5000/tiers/all \
  -H "Content-Type: application/json" \
  -d '{
    "indicator": "STD_RTD71",
    "k": 8
  }'
```

### 3. Classify Companies (KNN)
```bash
curl -X POST http://localhost:5000/classify/companies \
  -H "Content-Type: application/json" \
  -d '{
    "companies": [
      {
        "taxcode": "0100100008",
        "sector_unique_id": "46413",
        "features": {
          "STD_RTD71": 0.374,
          "empl_qtty": 6132,
          "STD_RTD1": 1.429
        }
      }
    ],
    "k": 5
  }'
```

### 4. Convert Values to Tiers
```bash
curl -X POST http://localhost:5000/score \
  -H "Content-Type: application/json" \
  -d '[
    {
      "taxcode": "0100100008",
      "sector": "G",
      "cluster_label": 2,
      "features": {
        "STD_RTD71": 0.374
      }
    }
  ]'
```

## 🏛️ Kiến trúc chi tiết

### Nguyên tắc thiết kế
- **Single Responsibility**: Mỗi service một chức năng
- **Dependency Injection**: Loose coupling giữa components
- **SOLID Principles**: Clean architecture
- **Separation of Concerns**: API, Business Logic, Infrastructure

### Core Services

#### Clustering Services
```python
KMeansService    # KMeans operations
MetricsService   # Quality metrics
ClusteringService # Pipeline orchestration
ClassificationService # KNN classification
```

#### Tiering Services
```python
TiersService     # Tier computation
ScoringService   # Value → tier mapping
PreprocessingService # Data preprocessing
```

### Configuration System
- `ClusteringConfig`: Feature mappings, default parameters
- Support Vietnamese feature descriptions
- Good/Bad mappings cho tiering (high_good/low_good)

## 🧪 Testing

### Unit Tests
```bash
pytest src/tests/unit/ -v
```

### Integration Tests
```bash
pytest src/tests/integration/ -v
```

### End-to-End Tests
```bash
pytest src/tests/e2e/ -v
```

### All Tests
```bash
pytest src/tests/ --cov=src --cov-report=html
```

## 🔧 Khắc phục sự cố

### Common Issues

#### "attempted relative import with no known parent package"
**Fix**: Chạy bằng `python -m src.main` từ project root

#### "No such file or directory: 'data/all_data'"
**Fix**: Đảm bảo thư mục data có cấu trúc đúng

#### "sklearn not available"
**Fix**: Install scikit-learn: `pip install scikit-learn`

#### Memory issues với KMeans
**Environment**: `OMP_NUM_THREADS=1` là automatically set

#### Classifier endpoint không hoạt động
**Fix**: Đảm bảo có `data/clustered_data/{A..T}.csv` files

### Performance Tuning
- Sử dụng KMeans `n_init=10` và `max_iter=300`
- Auto-select best k dựa trên silhouette score
- Cache tier computations
- Efficient CSV processing với pandas

### Logs và Debug
- Logs ở `src/utils/logger.py`
- Debug info trong console khi chạy dev mode
- Error details trong response khi có lỗi

## 🤝 Đóng góp

### Cách đóng góp
1. Fork repository
2. Tạo feature branch: `git checkout -b feature/new-feature`
3. Commit changes: `git commit -m 'Add new feature'`
4. Push to branch: `git push origin feature/new-feature`
5. Create Pull Request

### Development Setup
```bash
# Install dev dependencies
pip install -r requirements-dev.txt

# Run tests
pytest

# Run linting
black src/
flake8 src/
mypy src/
```

### Code Style
- **Black** cho formatting
- **Flake8** cho linting
- **MyPy** cho type checking
- **pytest** cho testing

## 📄 Giấy phép

Copyright © 2023-2024 Backend Team

Được phân phối dưới giấy phép MIT. Xem `LICENSE` để biết thêm chi tiết.

## 📚 Tài liệu bổ sung

- [API Documentation](docs/API.md) - Chi tiết API endpoints
- [File Structure](docs/WHATFILESDO.md) - Vai trò từng file/thư mục
- [OVERALL.md](OVERALL.md) - Tổng quan architecture

---

**Liên hệ**: backend team <team@example.com>
**Repository**: https://github.com/tranminhduc9/Backend_Merge
